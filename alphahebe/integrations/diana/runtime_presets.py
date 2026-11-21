"""Resolve one explicit shared model/runtime policy into role-owned contracts."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from alphahebe._internal.json_file import digest


def load_optimizer_config(path):
    path = Path(path)
    config = json.loads(path.read_text())
    reference = config.get("runtime_preset")
    if reference is None:
        return config
    if not isinstance(reference, str) or not reference:
        raise ValueError("runtime_preset must name an explicit JSON file")
    preset = json.loads((path.resolve().parent / reference).read_text())
    return apply_runtime_preset(config, preset)


def apply_runtime_preset(config, preset):
    required = {
        "schema",
        "model",
        "pi_version",
        "context_window",
        "output_budget",
        "reasoning",
        "sampling",
        "compaction",
        "transient_retries",
    }
    optional = {"solver_final_response_retries"}
    if (
        not isinstance(preset, dict)
        or not required <= set(preset)
        or set(preset) - required - optional
    ):
        raise ValueError("Invalid shared runtime preset fields")
    if preset["schema"] != "alphahebe.runtime-preset.v1" or preset["pi_version"] != "1.5.0":
        raise ValueError("Unsupported runtime preset schema or Pi version")
    if not isinstance(preset["model"], str) or not preset["model"]:
        raise ValueError("Runtime preset model must be explicit")
    # Diana's pure validator is also the native container's authority. Import
    # only when resolving this Diana composition, never from core methods.
    from alphadiana.harness.native import validate_pi_runtime_settings

    settings = {
        key: copy.deepcopy(preset[key])
        for key in (
            "context_window",
            "output_budget",
            "reasoning",
            "sampling",
            "compaction",
            "transient_retries",
        )
    }
    validate_pi_runtime_settings(
        settings, {"context_window": preset["context_window"], "reasoning": preset["reasoning"]}
    )
    result = copy.deepcopy(config)

    def assign(target, values, label):
        conflict = set(values).intersection(target)
        if conflict:
            raise ValueError(f"{label} conflicts with runtime_preset: {sorted(conflict)}")
        target.update(copy.deepcopy(values))

    agent = result["artifact"]["agent"]
    if agent["name"] != "pi":
        raise ValueError("The shared Pi preset requires a Pi solver")
    solver = agent["config"]
    if "solver_final_response_retries" in preset:
        from alphadiana.harness.native import validate_pi_final_response_retries

        retries = preset["solver_final_response_retries"]
        validate_pi_final_response_retries({**solver, "final_response_retries": retries})
        assign(solver, {"final_response_retries": retries}, "solver")
    for obsolete in ("max_tokens", "thinking_budget"):
        if obsolete in solver:
            raise ValueError(f"solver.{obsolete} conflicts with remaining-context preset")
    assign(
        solver,
        {
            "model": preset["model"],
            "reasoning": preset["reasoning"],
            "context_window": preset["context_window"],
            "runtime_settings": settings,
            "thinking_level_map": {"xhigh": "xhigh"},
            "model_compat": {
                "supportsDeveloperRole": False,
                "supportsReasoningEffort": False,
                "thinkingFormat": "chat-template",
                "chatTemplateKwargs": {
                    "enable_thinking": {"$var": "thinking.enabled"},
                    "preserve_thinking": True,
                    "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
                },
            },
        },
        "solver",
    )
    method = result["method"]
    sampling = preset["sampling"]
    if method == "gepa":
        reflection = result["optimizer"]["reflection"]
        if (
            "max_tokens" in reflection
            or "retry_max_tokens" in reflection
            or "thinking_token_budget" in reflection
        ):
            raise ValueError("Fixed reflection token caps conflict with runtime_preset")
        assign(
            reflection,
            {
                "model": preset["model"],
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                "generation_seed": sampling["seed"],
                "reasoning_effort": preset["reasoning"],
                "enable_thinking": True,
                "thinking_format": "chat-template",
                "context_window": preset["context_window"],
                "output_budget": "remaining_context",
                "max_transient_retries": preset["transient_retries"],
            },
            "reflection",
        )
        assign(
            result["optimizer"]["budget"],
            {"max_tokens": preset["context_window"]},
            "optimizer.budget",
        )
    elif method == "meta_harness":
        proposer = result["optimizer"]["proposer"]
        if proposer["kind"] != "pi":
            raise ValueError("This Meta-Harness preset requires the Pi proposer")
        runtime = proposer["runtime"]
        assign(
            runtime,
            {
                "model": preset["model"],
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                **({"top_k": sampling["top_k"]} if "top_k" in sampling else {}),
                "generation_seed": sampling["seed"],
                "thinking_level": preset["reasoning"],
                "thinking_format": "chat-template",
                "thinking_level_map": {"xhigh": "xhigh"},
                "context_window": preset["context_window"],
                "output_budget": "remaining_context",
                "auto_compaction": preset["compaction"]["enabled"],
                "compaction_reserve_tokens": preset["compaction"]["reserve_tokens"],
                "compaction_keep_recent_tokens": preset["compaction"]["keep_recent_tokens"],
                "verify_context_tokens": True,
                "max_transient_retries": preset["transient_retries"],
            },
            "proposer.runtime",
        )
        if "max_tokens" in runtime or "thinking_token_budget" in runtime:
            raise ValueError("Fixed proposer token caps conflict with runtime_preset")
    else:
        raise ValueError("Shared runtime preset currently supports GEPA and Meta-Harness")
    result["runtime_preset"] = {"settings": copy.deepcopy(preset), "digest": digest(preset)}
    return result

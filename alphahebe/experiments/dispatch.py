"""Dispatch the unified plan to existing method owners.

This module is intentionally thin: it does not implement a new search loop.
Prompt methods receive a target-harness bridge from the caller, while legacy
baseline configurations continue through ``alphahebe.experiments.runner``.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from alphahebe._internal.json_file import write_json
from alphahebe.experiments.unified import (
    BudgetLedger,
    CapabilityBlocked,
    UnifiedPlan,
    UnifiedSpecificationError,
    build_legacy_spec,
    write_plan,
)


class TargetHarnessBridge(Protocol):
    """Build the real target-harness seams consumed by prompt optimizers."""

    def prompt_context(self, plan: UnifiedPlan) -> Mapping[str, Any]: ...


def _context(plan: UnifiedPlan, context: Mapping[str, Any] | None) -> Mapping[str, Any]:
    value = dict(context or {})
    bridge = value.get("target_bridge")
    if bridge is not None:
        if not hasattr(bridge, "prompt_context"):
            raise UnifiedSpecificationError(
                "target_bridge must implement prompt_context(plan)"
            )
        value.update(dict(bridge.prompt_context(plan)))
    required = {
        "seed_text",
        "trainset",
        "valset",
        "task_llm",
        "reflection_llm",
        "score_fn",
    }
    missing = sorted(required - set(value))
    if missing:
        raise CapabilityBlocked(
            "prompt method requires a real target-harness bridge; missing context: "
            + ", ".join(missing)
        )
    return value


def _budget(plan: UnifiedPlan, context: Mapping[str, Any] | None, output: Path) -> Any:
    supplied = (context or {}).get("compute_budget")
    if supplied is not None:
        return supplied
    from alphahebe.search.compute import ComputeBudget

    config = plan.budgets.as_dict()
    # ComputeBudget owns method-specific call caps. Only pass fields it
    # understands; the outer ledger keeps the other counters distinct.
    allowed = set(ComputeBudget.__dataclass_fields__)
    values = {
        key: value
        for key, value in config.items()
        if key in allowed and value is not None
    }
    return ComputeBudget(**values) if values else ComputeBudget()


def _run_prompt_method(
    plan: UnifiedPlan, context: Mapping[str, Any] | None, output: Path
) -> dict[str, Any]:
    ctx = _context(plan, context)
    budget = _budget(plan, context, output)
    options = dict(plan.optimizer)
    steps = int(plan.search.get("iterations", options.pop("steps", 1)))
    batch_size = int(plan.search.get("batch_size", options.pop("batch_size", 1)))
    common = {
        "seed_text": ctx["seed_text"],
        "trainset": list(ctx["trainset"]),
        "valset": list(ctx["valset"]),
        "task_llm": ctx["task_llm"],
        "reflection_llm": ctx["reflection_llm"],
        "score_fn": ctx["score_fn"],
        "budget": budget,
        "steps": steps,
        "batch_size": batch_size,
        "optimizer_config": options,
        "run_identity": {"plan_digest": plan.identity, "method": plan.method},
    }
    if plan.method == "textgrad":
        from alphahebe.text_opt_methods.textgrad.optimizer import optimize_text

        selected, extras = optimize_text(**common)
    elif plan.method == "skillopt":
        from alphahebe.text_opt_methods.skillopt.optimizer import optimize_text

        selected, extras = optimize_text(**common)
    else:  # pragma: no cover - guarded by dispatch table
        raise UnifiedSpecificationError(f"{plan.method} is not a prompt adapter")
    result = {
        "schema": "alphahebe.unified-experiment-result.v1",
        "method": plan.method,
        "plan_digest": plan.identity,
        "selected_text": selected,
        "extras": extras,
        "artifact": plan.artifact,
        "measurement": plan.measurement,
    }
    write_json(output / "result.json", result)
    return result


def _legacy_from_unified(plan: UnifiedPlan) -> dict[str, Any]:
    """Produce the old runner shape for a newly-authored unified config."""

    target = dict(plan.target)
    model = dict(target.get("model") or {})
    harness = {
        "name": target.get("harness", "pi"),
        "version": target.get("version", "model-deployment-v1"),
        "config": dict(target.get("config") or {}),
    }
    if target.get("image") is not None:
        harness["image"] = target["image"]
    if target.get("source") is not None:
        harness["source"] = target["source"]
    artifact = dict(plan.artifact)
    if plan.method == "meta_harness":
        harness["source"] = artifact.get("source") or {
            "workspace": artifact.get("workspace"),
            "entrypoint": artifact.get("entrypoint"),
        }
    elif plan.method == "aflow":
        harness["config"].setdefault("workflow", artifact.get("workflow"))
    elif plan.method in {"textgrad", "skillopt"}:
        harness["config"].setdefault("system_prompt", artifact.get("prompt", ""))
    benchmark = dict(plan.measurement.get("benchmark") or {})
    benchmark.setdefault("name", "evox_problems")
    if "search_samples" in plan.measurement:
        benchmark["num_samples"] = plan.measurement["search_samples"]
    if "promotion_samples" in plan.measurement:
        benchmark["promotion_num_samples"] = plan.measurement["promotion_samples"]
    optimizer = dict(plan.optimizer)
    proposer = dict(
        plan.internal_models.get("proposer") or optimizer.get("proposer") or {}
    )
    return {
        "schema": "alphahebe.baseline-experiment.v1",
        "run_id": plan.output.get("run_id"),
        "harness": harness,
        "model": model,
        "benchmark": benchmark,
        "algorithm": {"name": plan.method, "optimizer": optimizer},
        "proposer": proposer or None,
        "training": plan.training or None,
        "max_trials": plan.search.get("max_trials", 4),
    }


def _native_composition(plan: UnifiedPlan) -> dict[str, Any]:
    """Build the existing Diana composition contract from a resolved plan."""

    measurement = plan.measurement
    search = measurement.get("search") or plan.search.get("search")
    promotion = measurement.get("promotion") or plan.search.get("promotion")
    if not isinstance(search, Mapping) or not isinstance(promotion, Mapping):
        raise CapabilityBlocked(
            f"{plan.method} execution requires explicit measurement.search and "
            "measurement.promotion envelopes; validation never invents evaluator settings"
        )
    artifact = dict(plan.artifact)
    if plan.method == "meta_harness":
        required = {"kind", "workspace", "revision", "entrypoint", "agent"}
    elif plan.method in {"gepa", "aflow"}:
        required = {"kind", "agent"}
    else:
        required = set()
    if required - set(artifact):
        raise UnifiedSpecificationError(
            f"{plan.method} artifact is missing required fields: {sorted(required - set(artifact))}"
        )
    return {
        "method": plan.method,
        "artifact": artifact,
        "search": dict(search),
        "promotion": dict(promotion),
        "optimizer": dict(plan.optimizer),
        "max_trials": int(plan.search.get("max_trials", 4)),
        "run_id": plan.output.get("run_id") or plan.method,
    }


def _run_dpo(plan: UnifiedPlan, output: Path) -> dict[str, Any]:
    """Delegate offline DPO to the installed backend without inventing data."""

    training = plan.training
    preference = Path(str(training["preference_data"])).expanduser()
    if not preference.is_file() or preference.is_symlink():
        raise CapabilityBlocked(
            "offline DPO preference_data must be an existing regular file"
        )
    reference = training.get("reference_model")
    cache = training.get("reference_cache")
    if not isinstance(reference, str) or not reference.strip():
        raise UnifiedSpecificationError(
            "offline DPO reference_model must be an explicit identity"
        )
    if not isinstance(cache, str) or not cache.strip():
        raise UnifiedSpecificationError(
            "offline DPO requires a prepared reference_cache path"
        )
    cache_path = Path(cache).expanduser()
    if not cache_path.is_dir() or cache_path.is_symlink():
        raise CapabilityBlocked(
            "offline DPO reference_cache must be an existing regular directory"
        )
    request = {
        "preference_data": str(preference.resolve()),
        "preference_data_sha256": __import__("hashlib")
        .sha256(preference.read_bytes())
        .hexdigest(),
        "reference_model": reference,
        "reference_cache": str(cache_path.resolve()),
        "output_dir": str(output / "dpo"),
        "config": dict(training),
    }
    backend = None
    for module_name in (
        "alphahebe.backends.verl.off_policy",
        "alphahebe.integrations.apollo.off_policy",
    ):
        try:
            backend = importlib.import_module(module_name)
            break
        except ModuleNotFoundError:
            continue
    if backend is None:
        raise CapabilityBlocked(
            "offline DPO backend is not installed; prepare AlphaApollo/verl before running dpo"
        )
    runner = getattr(backend, "run_request", None) or getattr(backend, "run", None)
    if runner is None:
        raise CapabilityBlocked(
            "offline DPO backend exposes neither run_request nor run"
        )
    result = runner(request)
    return {"method": "dpo", "reference_model": reference, "result": result}


def _run_control(
    plan: UnifiedPlan, context: Mapping[str, Any] | None, output: Path
) -> dict[str, Any]:
    """Run a control/agent recipe through an explicit target-harness owner."""

    value = dict(context or {})
    bridge = value.get("target_bridge")
    runner_name = "run_baseline" if plan.method == "none" else "run_agent"
    runner = value.get(runner_name)
    if runner is None and bridge is not None:
        runner = getattr(bridge, runner_name, None)
    if runner is None:
        raise CapabilityBlocked(
            f"{plan.method} requires an explicit target-harness {runner_name} callback; "
            "the unified entry point never substitutes a plain LLM evaluator"
        )
    result = runner(plan)
    report = {"method": plan.method, "plan_digest": plan.identity, "result": result}
    write_json(output / "result.json", report)
    return report


def run_plan(
    plan: UnifiedPlan,
    output: str | Path,
    *,
    context: Mapping[str, Any] | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute one plan and persist durable identity before dispatch."""

    root = Path(output).resolve()
    if resume and not root.is_dir():
        raise FileNotFoundError("resume requires an existing output directory")
    if plan.resume.get("enabled") and not resume:
        raise UnifiedSpecificationError(
            "plan enables resume but run was not invoked with --resume"
        )
    if plan.method == "aflow" and resume:
        raise UnifiedSpecificationError(
            "AFlow resume is explicitly unsupported; start a linked run"
        )
    if resume:
        identity_path = root / "resolved-plan.json"
        if not identity_path.is_file():
            raise FileNotFoundError("resume requires the original resolved-plan.json")
        previous = json.loads(identity_path.read_text())
        if (
            previous.get("schema") != plan.resolved.get("schema")
            or previous.get("method") != plan.method
        ):
            raise UnifiedSpecificationError(
                "resume identity changed; use a new output directory"
            )
    write_plan(plan, root)
    ledger = BudgetLedger(plan.budgets, path=root / "budget-ledger.json")
    if plan.method in {"textgrad", "skillopt"}:
        result = _run_prompt_method(plan, context, root)
    elif plan.method in {"none", "agent_driven"} and plan.legacy is None:
        result = _run_control(plan, context, root)
    elif plan.method == "dpo":
        result = _run_dpo(plan, root)
    elif plan.legacy is not None:
        from alphahebe.experiments.runner import run_baseline

        legacy_spec = build_legacy_spec(plan)
        result = run_baseline(legacy_spec, root / "legacy", resume=resume)
    elif plan.method in {"gepa", "meta_harness", "aflow"}:
        from alphahebe.integrations.diana.optimize import run

        result = run(_native_composition(plan), root / "native", resume=resume)
    else:
        # The native Diana optimizer already owns the controller, journals and
        # protected evidence. This adapter only translates the unified schema.
        from alphahebe.experiments.config import load_spec
        from alphahebe.experiments.runner import run_baseline

        legacy_spec = load_spec(_legacy_from_unified(plan))
        result = run_baseline(legacy_spec, root / "legacy", resume=resume)
    report = {
        "schema": "alphahebe.unified-experiment-report.v1",
        "plan_digest": plan.identity,
        "method": plan.method,
        "result": result,
        "budget_ledger": ledger.state,
    }
    write_json(root / "experiment.json", report)
    return report


__all__ = ["TargetHarnessBridge", "run_plan"]

"""Compile baseline plans into existing execution owners, then dispatch once."""

from __future__ import annotations

import copy
import inspect
import os
from collections.abc import Mapping
from pathlib import Path

from alphahebe._internal.json_file import write_json
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.workflows.baselines.config import MODEL_ALGORITHMS
from alphahebe.workflows.baselines.unified import (
    OPTIMIZATION_METHODS,
    UnifiedSpecificationError,
    build_legacy_spec,
    write_plan,
)

_BUDGET_FIELDS = {
    "solver_calls": "task_calls",
    "reflection_calls": "reflection_calls",
    "target_measurements": "verify_calls",
    "output_tokens": "max_tokens",
    "wall_seconds": "wall_time_s",
}


def _budget(plan, context=None, output=None):
    if context:
        raise UnifiedSpecificationError("Execution bindings must come from the resolved plan")
    unsupported = set(plan.budgets.as_dict()) - set(_BUDGET_FIELDS)
    if unsupported:
        raise UnifiedSpecificationError(
            f"This native method cannot enforce budgets {sorted(unsupported)}"
        )
    base = dict(plan.optimizer.get("budget", {}))
    for name, value in plan.budgets.as_dict().items():
        key = _BUDGET_FIELDS[name]
        if key in base:
            raise UnifiedSpecificationError(f"budgets.{name} duplicates optimizer.budget.{key}")
        base[key] = value
    return ComputeBudget.from_config(base)


def _reflection(settings):
    from alphahebe.integrations.providers.openai import OpenAIMessageLLM
    from alphahebe.workflows.baselines.runner import _public_endpoint

    value = dict(settings)
    if value.get("kind") in {"codex", "codex_remote"}:
        return _proposer(value, base_dir=".")
    if "name" in value:
        if "model" in value:
            raise UnifiedSpecificationError("reflection.name and reflection.model conflict")
        value["model"] = value.pop("name")
    endpoint_env = value.pop("api_base_env", None)
    if endpoint_env is not None:
        if "base_url" in value:
            raise UnifiedSpecificationError("reflection endpoint has two authorities")
        value["base_url"] = os.environ.get(endpoint_env, "")
    allowed = set(inspect.signature(OpenAIMessageLLM).parameters) - {"client"}
    if set(value) - allowed:
        raise UnifiedSpecificationError(
            f"Unknown reflection settings: {sorted(set(value) - allowed)}"
        )
    if not value.get("model"):
        raise UnifiedSpecificationError("reflection.model is required")
    value["base_url"] = _public_endpoint(value.get("base_url", ""), "reflection.base_url")
    # The explicit inert client makes the transport's own constructor validate
    # every option without creating a network client or reading credentials.
    OpenAIMessageLLM(**value, client=object())
    return value


def _proposer(settings, *, base_dir):
    """Validate the selected existing proposer without starting its runtime."""
    from alphahebe.integrations.pi.proposer import PiCodeProposer
    from alphahebe.integrations.providers.codex import CodexProposer
    from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer
    from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer
    from alphahebe.workflows.baselines.runner import _public_endpoint

    value = copy.deepcopy(dict(settings))
    kind = value.pop("kind", "codex")
    providers = {
        "codex": CodexProposer,
        "codex_remote": RemoteCodexProposer,
        "pi": PiCodeProposer,
        "structured_chat": StructuredChatCodeProposer,
    }
    if not isinstance(kind, str) or kind not in providers:
        raise UnifiedSpecificationError(
            "Proposer kind must be codex, codex_remote, pi or structured_chat"
        )
    if "workspace" in value or "client" in value:
        raise UnifiedSpecificationError("Proposer workspace and client belong to execution")
    if "base_url" in value:
        value["base_url"] = _public_endpoint(value["base_url"], "proposer.base_url")
    try:
        inspect.signature(providers[kind]).bind(workspace=Path(base_dir), **value)
    except TypeError as error:
        raise UnifiedSpecificationError(
            f"Invalid {kind} proposer configuration: {error}"
        ) from error
    if kind == "pi":
        from alphahebe.workflows.fixed.config import _pi_model

        value["runtime"] = _pi_model(value["runtime"], "proposer.runtime", Path(base_dir))
    providers[kind].validate_options(**value)
    return {"kind": kind, **value}


def _legacy_from_unified(plan):
    target = plan.target
    if target.get("endpoint") or target.get("search_envelope") or target.get("promotion_envelope"):
        raise UnifiedSpecificationError("Use target.model.api_base and measurement envelopes")
    harness = {
        "name": target["harness"],
        "version": target.get("version") or "model-deployment-v1",
        "config": copy.deepcopy(target.get("config", {})),
    }
    runtime = target.get("runtime", "diana")
    if harness["name"] == "opencode" and runtime in {"process", "docker", "podman"}:
        mode = "host" if runtime == "process" else runtime
        if harness["config"].get("runtime", ""):
            raise UnifiedSpecificationError("target.runtime conflicts with OpenCode runtime")
        if harness["config"].get("controller_mode", mode) != mode:
            raise UnifiedSpecificationError("target.runtime conflicts with controller_mode")
        harness["config"]["controller_mode"] = mode
    elif runtime != "diana":
        if "runtime" in harness["config"] and harness["config"]["runtime"] != runtime:
            raise UnifiedSpecificationError("target.runtime conflicts with target.config.runtime")
        harness["config"]["runtime"] = runtime
    for key in ("image", "image_env", "source"):
        if key in target:
            harness[key] = target[key]
    if (
        plan.artifact.get("prompt") is not None
        and plan.artifact.get("edit_route") != "candidate_ts"
    ):
        if "system_prompt" in harness["config"]:
            raise UnifiedSpecificationError(
                "artifact.prompt conflicts with target.config.system_prompt"
            )
        harness["config"]["system_prompt"] = plan.artifact["prompt"]
    config = {
        "schema": "alphahebe.baseline-experiment.v1",
        "harness": harness,
        "model": target.get("model", {}),
        "benchmark": plan.measurement.get("benchmark", {}),
        "algorithm": {"name": plan.method, "optimizer": plan.optimizer},
        **({"training": plan.training} if plan.training else {}),
        **(
            {"max_trials": plan.search.get("max_trials", 4)}
            if plan.method in {"gepa", "meta_harness"}
            else {}
        ),
        "run_id": plan.output.get("run_id"),
    }
    if plan.measurement.get("benchmark", {}).get("provenance_mode") == "source_snapshot":
        config["acceptance"] = {"promotion": "disabled"}
    return config


def _native_composition(plan):
    from dataclasses import asdict

    from alphahebe.integrations.diana.harnesses.pi_workflow import (
        PI_WORKFLOW_KEY,
        split_pi_workflow_agent,
    )
    from alphahebe.integrations.diana.optimization.optimize import (
        OPTIMIZER_OPTION_FIELDS,
        _aflow_policy,
        _envelopes,
        _task_inventory,
    )
    from alphahebe.integrations.diana.runtime.native import validate_target_config
    from alphahebe.workflows.baselines.config import load_spec
    from alphahebe.workflows.baselines.runner import (
        _agent_material,
        _envelope_kwargs,
        _source_revision,
    )

    artifact = plan.artifact
    workflow = artifact.get("workflow")
    if artifact.get("constraints") or artifact.get("immutable"):
        raise UnifiedSpecificationError(
            "Use fixed prompt/source scope or AFlow mutable_paths; "
            "arbitrary artifact constraints are unsupported"
        )
    if workflow is not None and plan.method != "aflow":
        raise UnifiedSpecificationError("artifact.workflow is supported only for AFlow on Pi")
    legacy = _legacy_from_unified(plan)
    if plan.target.get("source") or (plan.method != "meta_harness" and artifact.get("source")):
        raise UnifiedSpecificationError("Only Meta-Harness consumes artifact.source")
    if artifact.get("agent") is not None:
        raise UnifiedSpecificationError(
            "Use target for the complete agent binding; artifact.agent is ambiguous"
        )
    # Reuse the established model endpoint, image and credential handling.
    legacy["algorithm"] = {"name": "none"}
    legacy.pop("training", None)
    legacy.pop("max_trials", None)
    measurement = plan.measurement
    search, promotion = measurement.get("search"), measurement.get("promotion")
    benchmark = measurement.get("benchmark")
    search_only = measurement.get("search_only", False)
    if search_only and search is not None:
        promotion = copy.deepcopy(search)
    if benchmark and (search is not None or promotion is not None):
        raise UnifiedSpecificationError(
            "Choose either measurement.benchmark or explicit measurement envelopes"
        )
    if benchmark:
        baseline = load_spec(legacy)
        search = _envelope_kwargs(baseline, "search", credentials=True)
        promotion = _envelope_kwargs(baseline, "promotion", credentials=True)
    else:
        from alphahebe.workflows.baselines.config import (
            AlgorithmSpec,
            BaselineSpec,
            BenchmarkSpec,
            load_target,
        )

        harness, model = load_target(legacy)
        baseline = BaselineSpec(
            harness,
            model,
            BenchmarkSpec("ale_bench"),
            AlgorithmSpec("none"),
        )
    agent = _agent_material(baseline)
    if PI_WORKFLOW_KEY in agent["config"]:
        raise UnifiedSpecificationError("Declare the Pi workflow through artifact.workflow")
    if not isinstance(search, Mapping) or not isinstance(promotion, Mapping):
        raise UnifiedSpecificationError(
            "Provide both measurement.search and measurement.promotion, or a benchmark"
        )
    search, promotion = copy.deepcopy(dict(search)), copy.deepcopy(dict(promotion))
    for name, envelope in (("search", search), ("promotion", promotion)):
        for public, consumer, container in (
            ("concurrency", "max_concurrent", envelope["configuration"]),
            ("timeout_seconds", "timeout_seconds", envelope),
        ):
            if public not in measurement:
                continue
            existing = container.get(consumer)
            if benchmark and public == "timeout_seconds" and "timeout_seconds" not in benchmark:
                existing = None
            if existing is not None and existing != measurement[public]:
                raise UnifiedSpecificationError(
                    f"measurement.{public} conflicts with {name}.{consumer}"
                )
            container[consumer] = measurement[public]
    explicit_key = plan.target.get("model", {}).get("api_key_env")
    for envelope in (search, promotion):
        refs = envelope.setdefault("credential_env", {})
        if explicit_key is not None and "api_key" in refs and refs["api_key"] != explicit_key:
            raise UnifiedSpecificationError("Target and envelope credential references conflict")
        refs.setdefault("api_key", explicit_key or "OPENAI_API_KEY")
    declared = plan.declared.get("measurement", {})
    for name, envelope in (("search", search), ("promotion", promotion)):
        key = name + "_samples"
        requested = declared.get(key)
        configured = envelope["configuration"].get("num_samples")
        if benchmark and "num_samples" not in benchmark:
            # The legacy compiler injected a default for an omitted count.
            configured = None
        if requested is not None and configured is not None and configured != requested:
            raise UnifiedSpecificationError(
                f"measurement.{name}_samples conflicts with envelope num_samples"
            )
        samples = requested if requested is not None else configured
        if samples is None:
            samples = measurement[key]
        envelope["configuration"]["num_samples"] = samples
    options = copy.deepcopy(plan.optimizer)
    if "reflection" in options:
        options["reflection"] = _reflection(options["reflection"])
    for key, settings in plan.internal_models.items():
        if key not in ({"proposer"} if plan.method == "meta_harness" else {"reflection"}):
            raise UnifiedSpecificationError(f"{plan.method} does not consume internal_models.{key}")
        if key in options:
            raise UnifiedSpecificationError(f"internal_models.{key} duplicates optimizer.{key}")
        options[key] = dict(settings) if key == "proposer" else _reflection(settings)
    if "proposer" in options:
        options["proposer"] = _proposer(options["proposer"], base_dir=plan.base_dir)
    iterations_key = (
        "iterations"
        if plan.method == "meta_harness"
        else "rounds"
        if plan.method == "aflow"
        else "steps"
    )
    requested_search = plan.declared.get("search", {})
    if "iterations" in requested_search and iterations_key in options:
        raise UnifiedSpecificationError(f"search.iterations duplicates optimizer.{iterations_key}")
    options.setdefault(iterations_key, plan.search.get("iterations", 1))
    if plan.method in {"textgrad", "skillopt"}:
        if "batch_size" in requested_search and "batch_size" in options:
            raise UnifiedSpecificationError("search.batch_size duplicates optimizer.batch_size")
        options.setdefault("batch_size", plan.search.get("batch_size", 1))
    elif plan.search.get("batch_size", 1) != 1:
        raise UnifiedSpecificationError(
            "This route uses a complete envelope, not search.batch_size"
        )
    if plan.method in {"gepa", "textgrad", "skillopt"}:
        options["budget"] = asdict(_budget(plan))
        if "output_tokens" in plan.budgets.as_dict() or "max_tokens" in plan.optimizer.get(
            "budget", {}
        ):
            cap = options["budget"]["max_tokens"]
            agent["config"]["max_tokens"] = min(agent["config"].get("max_tokens", cap), cap)
            if "reflection" in options and options["reflection"].get("kind") not in {
                "codex",
                "codex_remote",
            }:
                options["reflection"]["max_tokens"] = min(
                    options["reflection"].get("max_tokens", cap), cap
                )
    elif plan.budgets.as_dict():
        raise UnifiedSpecificationError(
            "Use method-owned limits; outer budget counters are unsupported for this route"
        )
    unknown = set(options) - OPTIMIZER_OPTION_FIELDS[plan.method]
    if unknown:
        raise UnifiedSpecificationError(f"Unknown {plan.method} options: {sorted(unknown)}")
    if plan.method == "gepa":
        from alphahebe.optimization.methods.text.gepa.engine import validate_options

        engine = options.get("engine", {})
        if set(engine) & {"run_dir", "resume"}:
            raise UnifiedSpecificationError("Workflow GEPA owns resume through its call journals")
        validate_options(engine, batch_size=1)
        if type(options["steps"]) is not int or options["steps"] < 0:
            raise UnifiedSpecificationError("GEPA steps must be a nonnegative integer")
    if "diagnosis" in options:
        from alphahebe.integrations.diana.optimization.diagnosis import diagnosis_configuration

        diagnosis_configuration(options["diagnosis"])
    if plan.method == "meta_harness":
        from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer

        MetaHarnessOptimizer(
            artifact_adapter=None,
            proposer=None,
            objective=options.get("objective"),
            iterations=options["iterations"],
        )
        if plan.search["max_trials"] < options["iterations"] + 1:
            raise UnifiedSpecificationError("Meta-Harness requires baseline plus iteration trials")
        source = artifact["source"]
        if source["entrypoint"].endswith(".txt"):
            from alphahebe.integrations.diana.harnesses.prompt_harness import validate_prompt_target

            if "prompt" in artifact:
                raise UnifiedSpecificationError(
                    "Use the text entrypoint, not a second artifact.prompt"
                )
            validate_prompt_target(agent)
        elif agent["name"] == "opencode":
            raise UnifiedSpecificationError(
                "OpenCode source edits are unsupported; use a .txt prompt"
            )
        material = {
            "kind": "source",
            "agent": agent,
            "workspace": source["workspace"],
            "entrypoint": source["entrypoint"],
            "revision": _source_revision(
                Path(source["workspace"]),
                source["entrypoint"],
                full_harness=source.get("edit_scope") == "full_harness",
            ),
        }
        if source.get("edit_scope") == "full_harness":
            material["edit_scope"] = "full_harness"
    else:
        material = {"kind": "configuration", "agent": agent}
        if plan.method in {"gepa", "textgrad"} and artifact.get("edit_route") == "candidate_ts":
            from alphahebe.integrations.diana.harnesses.prompt_harness import package_prompt_slot

            material["agent"] = package_prompt_slot(agent, artifact.get("prompt", ""))
            for envelope in (search, promotion):
                envelope["imports"] = list(
                    dict.fromkeys(
                        [
                            *envelope.get("imports", []),
                            "alphahebe.integrations.diana.harnesses.prompt_harness",
                        ]
                    )
                )
        if plan.method == "skillopt" and artifact["kind"] == "skill":
            from alphahebe.integrations.diana.harnesses.skill_harness import package_skill

            material["agent"] = package_skill(
                agent, artifact["skill"], edit_route=artifact.get("edit_route", "vanilla")
            )
            for envelope in (search, promotion):
                envelope["imports"] = list(
                    dict.fromkeys(
                        [
                            *envelope.get("imports", []),
                            "alphahebe.integrations.diana.harnesses.skill_harness",
                        ]
                    )
                )
    if workflow is not None:
        material["agent"] = {
            **agent,
            "config": {**agent["config"], PI_WORKFLOW_KEY: workflow},
        }
        split_pi_workflow_agent(material["agent"])
        options.setdefault("mutable_paths", [["config", PI_WORKFLOW_KEY]])
    config = {
        "method": plan.method,
        "artifact": material,
        "search": search,
        "promotion": promotion,
        "optimizer": options,
        "max_trials": plan.search["max_trials"],
        "run_id": plan.output.get("run_id") or plan.method,
    }
    if plan.run_budget:
        config["run_budget"] = plan.run_budget
        for authority in ("search", "promotion"):
            config[authority]["configuration"].setdefault("task_retries", 0)
    if "solution_rounds" in measurement:
        from alphahebe.integrations.diana.optimization.math_evolution import validate_math_evolution

        config["solution_rounds"] = measurement["solution_rounds"]
        validate_math_evolution(config)
    if "solution_start" in measurement:
        config["solution_start"] = measurement["solution_start"]
        if "solution_rounds" not in measurement:
            from alphahebe.integrations.diana.optimization.ale_evolution import (
                validate_ale_evolution,
            )

            validate_ale_evolution(config)
    if search_only:
        if plan.run_budget:
            raise UnifiedSpecificationError(
                "Search-only search uses its measured block/trial limits"
            )
        config.pop("promotion")
        config["acceptance"] = {"promotion": "disabled"}
        if "solution_rounds" not in measurement:
            cfg = config["search"]["configuration"]
            if cfg["benchmark_name"] != "ale_bench" or cfg.get("ale_feedback") is None:
                raise UnifiedSpecificationError("Search-only requires math rounds or ALE feedback")
        from alphahebe.integrations.diana.optimization.optimize import validate_public_search

        validate_public_search(config)
        validate_target_config(agent)
        return config
    _envelopes(config)
    if plan.run_budget:
        from alphahebe.integrations.diana.optimization.optimize import validate_run_budget

        validate_run_budget(config)
    if plan.method == "aflow":
        from alphahebe.optimization.methods.text.aflow.optimizer import validate_options

        validate_options(
            **{
                key: value
                for key, value in options.items()
                if key not in {"root", "reflection", "mutable_paths"}
            }
        )
        _aflow_policy(options.get("mutable_paths"), pi_workflow=workflow is not None)
        if not options.get("root"):
            raise UnifiedSpecificationError("AFlow requires its pinned upstream root")
        if plan.search["max_trials"] < 2 * options.get("validation_rounds", 1):
            raise UnifiedSpecificationError("AFlow requires incumbent and child trial capacity")
    if plan.method in {"textgrad", "skillopt"}:
        from alphahebe.integrations.diana.optimization.prompt_workflow import validate_options

        validate_options(plan.method, options)
        cfg = search["configuration"]
        inventory = _task_inventory(cfg)
        if len(inventory) != 1 or cfg["num_samples"] != 1:
            raise UnifiedSpecificationError(
                "Prompt bridge requires one frozen search problem and one sample"
            )
    validate_target_config(agent)
    return config


def _legacy_plan(spec):
    # Checkpoint training owns its harness and does not consume remote agent settings.
    if spec.harness.name == "opencode" and spec.algorithm.name not in MODEL_ALGORITHMS:
        from alphahebe.workflows.baselines.runner import _agent_material

        _agent_material(spec)
    return "legacy", spec


def prepare_plan(plan, output=None):
    """Resolve the actual consumer contract without launching external work."""
    if plan.legacy is not None:
        return _legacy_plan(build_legacy_spec(plan))
    if plan.measurement.get("repeats", 1) != 1:
        raise UnifiedSpecificationError(
            "Whole-run repeats require separate frozen output directories"
        )
    for name in ("retention",):
        if name in plan.measurement:
            raise UnifiedSpecificationError(f"Set {name} at its evaluation envelope owner")
    if set(plan.search) - {"iterations", "batch_size", "max_trials"}:
        raise UnifiedSpecificationError(
            "Unsupported search settings; use the selected native optimizer namespace"
        )
    if set(plan.output) - {"run_id"}:
        raise UnifiedSpecificationError(
            "Output location is owned by --output; retention is not implemented"
        )
    if plan.resume.get("identity") is not None:
        raise UnifiedSpecificationError(
            "Resume identity is derived from the complete resolved plan"
        )
    if (plan.pipeline or plan.campaign) and plan.method != "agent_driven":
        raise UnifiedSpecificationError("pipeline/campaign settings apply only to agent_driven")
    if plan.measurement.get("engineering"):
        from alphahebe.integrations.diana.optimization.engineering import prepare_engineering

        return "engineering", prepare_engineering(plan)
    if plan.method == "tthe_frozen":
        raise UnifiedSpecificationError("tthe_frozen requires measurement.engineering")
    if plan.method in OPTIMIZATION_METHODS:
        if plan.training:
            raise UnifiedSpecificationError("Harness optimization cannot consume training settings")
        return "native", _native_composition(plan)
    if plan.method == "agent_driven":
        from alphahebe.workflows.fixed.config import parse_pipeline_config

        if bool(plan.pipeline) == bool(plan.campaign):
            raise UnifiedSpecificationError(
                "agent_driven requires exactly one existing pipeline or campaign configuration"
            )
        # The existing parser owns every runtime, mutation and campaign control.
        duplicate = set(plan.declared) & {
            "target",
            "artifact",
            "budgets",
            "run_budget",
            "internal_models",
            "training",
            "measurement",
            "search",
            "resume",
            "output",
        }
        if duplicate:
            raise UnifiedSpecificationError(
                f"Agent mode controls belong to pipeline, not {sorted(duplicate)}"
            )
        if plan.campaign:
            from alphahebe.workflows.numeric.campaign import parse_campaign_config

            return "campaign", parse_campaign_config(plan.campaign, base_dir=Path(plan.base_dir))
        return "agent", parse_pipeline_config(plan.pipeline, base_dir=Path(plan.base_dir))
    if plan.run_budget:
        raise UnifiedSpecificationError("run_budget is currently owned by native optimization")
    if plan.method not in OPTIMIZATION_METHODS and plan.method != "agent_driven":
        if plan.optimizer or plan.declared.get("search"):
            raise UnifiedSpecificationError("This route does not consume optimizer/search controls")
        if any(
            key in plan.declared.get("measurement", {})
            for key in ("search", "promotion", "search_samples")
        ):
            raise UnifiedSpecificationError(
                "Use measurement.benchmark for this baseline/training route"
            )
        if (
            set(plan.artifact) - {"kind", "prompt", "constraints", "immutable"}
            or plan.artifact.get("constraints")
            or plan.artifact.get("immutable")
        ):
            raise UnifiedSpecificationError("Unsupported baseline/training artifact controls")
    if plan.budgets.as_dict() or plan.internal_models:
        raise UnifiedSpecificationError(
            "This route uses its existing training/solver limits, not native optimizer budgets"
        )
    if plan.method == "dpo":
        if plan.declared.get("measurement") or plan.artifact.get("prompt"):
            raise UnifiedSpecificationError("Offline DPO has no automatic evaluator/prompt path")
        declared_target = plan.declared.get("target", {})
        if set(declared_target) - {"model"} or set(declared_target.get("model", {})) - {
            "checkpoint_path"
        }:
            raise UnifiedSpecificationError("Offline DPO target only accepts model.checkpoint_path")
        from alphahebe.workflows.baselines.offline import dpo_configuration

        return "dpo", dpo_configuration(plan, output or "DPO_OUTPUT")
    from alphahebe.workflows.baselines.config import load_spec

    raw = _legacy_from_unified(plan)
    for name in ("concurrency", "timeout_seconds"):
        if name in plan.measurement:
            key = "max_concurrent" if name == "concurrency" else name
            if key in raw["benchmark"]:
                raise UnifiedSpecificationError(f"measurement.{name} duplicates benchmark.{key}")
            raw["benchmark"][key] = plan.measurement[name]
    supplied_samples = plan.declared.get("measurement", {}).get("promotion_samples")
    if supplied_samples is not None:
        if "num_samples" in raw["benchmark"]:
            raise UnifiedSpecificationError("promotion_samples duplicates benchmark.num_samples")
        raw["benchmark"]["num_samples"] = supplied_samples
    return _legacy_plan(load_spec(raw))


def effective_plan(route, config):
    """Serialize the exact consumer contract without credentials or runtime objects."""
    if route == "legacy":
        value = config.resolved()
    elif route == "agent":
        value = config.identity
    elif route == "dpo":
        from omegaconf import OmegaConf

        value = OmegaConf.to_container(config, resolve=True)
    else:
        value = config
    return {"route": route, "configuration": value}


def run_plan(
    plan, output, *, context=None, resume=False, recovery_binding=None, scorer_preflight=None
):
    if recovery_binding is not None and (not resume or plan.legacy is not None):
        raise UnifiedSpecificationError("Recovery binding requires a native resume")
    if context:
        raise UnifiedSpecificationError("Runtime callback injection is not a public baseline route")
    if plan.resume.get("enabled") and not resume:
        raise UnifiedSpecificationError("resume.enabled requires --resume; no work was started")
    root = Path(output).resolve()
    route, config = prepare_plan(plan, root)
    if plan.legacy is not None:
        # Preserve historical output layout and the existing native resume owner.
        from alphahebe.workflows.baselines.runner import run_baseline

        if (root / "resolved-plan.json").exists():
            write_plan(plan, root)
        result = run_baseline(config, root, resume=resume, scorer_preflight=scorer_preflight)
        write_plan(plan, root)
        return result
    if resume and (route != "native" or plan.method not in {"gepa", "meta_harness", "aflow"}):
        raise UnifiedSpecificationError("This route does not support resume; no work was started")
    root = Path(output).resolve()
    if resume and not (root / "resolved-plan.json").is_file():
        raise FileNotFoundError("Resume requires the original resolved plan")
    if recovery_binding is not None and route != "native":
        raise UnifiedSpecificationError("Recovery binding requires a native resume")
    if route == "dpo":
        from alphahebe.workflows.baselines.offline import validate_dpo_launch, validate_dpo_runtime

        validate_dpo_runtime()
        validate_dpo_launch(config)
    write_plan(plan, root)
    write_json(root / "execution-plan.json", effective_plan(route, config))
    if scorer_preflight is not None and not resume:
        write_json(root / "scorer-preflight.json", scorer_preflight)
    if route == "dpo":
        from alphahebe.workflows.baselines.offline import run_dpo

        result = run_dpo(config)
    elif route == "engineering":
        from alphahebe.integrations.diana.optimization.engineering import run_engineering

        result = run_engineering(config, root / "engineering")
    elif route == "native":
        from alphahebe.integrations.diana.optimization.optimize import run

        result = run(config, root / "native", resume=resume, recovery_binding=recovery_binding)
    elif route == "agent":
        from alphahebe.workflows.fixed.runtime import run_pipeline

        result = run_pipeline(config)
    elif route == "campaign":
        from alphahebe.workflows.numeric.campaign import run_campaign

        result = run_campaign(config, output=root / "campaign")
    else:
        from alphahebe.workflows.baselines.runner import run_baseline

        result = run_baseline(config, root / "legacy", resume=resume)
    report = {
        "schema": "alphahebe.unified-experiment-report.v1",
        "plan_digest": plan.identity,
        "method": plan.method,
        "result": result,
    }
    write_json(root / "experiment.json", report)
    # Retain saved evidence until inner recovery admission and execution succeed.
    if scorer_preflight is not None and resume:
        write_json(root / "scorer-preflight.json", scorer_preflight)
    return report

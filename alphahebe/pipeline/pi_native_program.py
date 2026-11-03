"""Bind Pi-generated Python programs and native execution to the YAML pipeline.

Current benchmark bindings use a prepared EvoX catalog and platform-native isolation.
The recipe owns experiment settings; the catalog owns original benchmark assets.
No optimizer receives the protected evaluator or ARC final answers. Search,
promotion, final auditing, exports and recovery retain their existing owners.
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import yaml
from alphadiana.benchmarks.evox.benchmark import EvoXNativeBenchmark
from alphadiana.benchmarks.evox.catalog import (
    CANDIDATE_INPUT_CONTRACT,
    validate_native_task,
)
from alphadiana.engine.native_runtime import NativeProgramConfig, NativePythonRunner

from alphahebe._internal.json_file import digest
from alphahebe.evidence import SearchTrialFeedback
from alphahebe.integrations.configuration_search import ConfigurationFileAdapter
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.pi_source_target import (
    PiSourceTargetDianaExecutor,
    PiSourceTargetTrainingFeedback,
)
from alphahebe.integrations.diana.pi_target import (
    PiTargetDianaExecutor,
    PiTargetTrainingFeedback,
    validate_target_artifact,
)
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.integrations.pi.source_target import PiSourceTargetConfig, PiSourceTargetRunner
from alphahebe.integrations.source_search import SourceFileAdapter
from alphahebe.pipeline.config import _path as _recipe_path
from alphahebe.pipeline.config import _RecipeLoader, parse_pipeline_config
from alphahebe.pipeline.diana import configuration_candidate, create_diana_task, source_candidate
from alphahebe.pipeline.task import require_keys

_HARNESS_FIELDS = {"system_prompt", "stages", "submit_description"}
_TASK_PATHS = {
    "source_repository",
    "seed_file",
    "evaluator_file",
    "evaluator_tree",
    "official_config",
}
_BINDING_PATHS = {"evaluator_file", "evaluator_tree"}


def _path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Native recipe paths must be nonempty strings")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def _asset_paths(task, base):
    """Only execution-owned paths are resolved; descriptive metadata is not a knob."""
    task = copy.deepcopy(task)
    for key in _TASK_PATHS:
        if key in task:
            task[key] = _path(task[key], base)
    task["helper_files"] = {
        key: _path(value, base) for key, value in task.get("helper_files", {}).items()
    }

    def binding(value):
        for key in _BINDING_PATHS:
            if key in value:
                value[key] = _path(value[key], base)
        if "data_files" in value:
            value["data_files"] = {
                _path(key, base): sha for key, sha in value["data_files"].items()
            }
        for key in ("DATA_ROOT", "ARC_TASK_FILE"):
            if key in value.get("evaluator_env", {}):
                value["evaluator_env"][key] = _path(value["evaluator_env"][key], base)

    binding(task)
    for value in task.get("mode_bindings", {}).values():
        binding(value)
    return task


def _pi_config(model):
    if not isinstance(model, dict) or model.get("backend") != "pi":
        raise ValueError("Native Pi recipes require models.target.backend=pi")
    values = {key: value for key, value in model.items() if key not in {"backend", "options"}}
    return PiOptimizerConfig(**{**values, **model.get("options", {})})


def _target(model):
    config = _pi_config(model)
    if config.isolate_process_group or not config.require_tool_call:
        raise ValueError(
            "Native target options require isolate_process_group=false and require_tool_call=true"
        )
    if config.timeout_seconds is None:
        raise ValueError("Native target sessions require a finite configured timeout_seconds")
    return config


def _source_target(model):
    config = _pi_config(model)
    if config.isolate_process_group or config.require_tool_call:
        raise ValueError(
            "Source Pi target requires isolate_process_group=false and require_tool_call=false; "
            "source submit is distinct from a model tool call"
        )
    if config.timeout_seconds is None:
        raise ValueError("Source Pi requires a finite whole-target timeout_seconds")
    return config


def pi_native_executor(*, output_root, envelope, model, execution_context):
    return PiTargetDianaExecutor(
        output_root, envelope, target=_target(model), execution_context=execution_context
    )


def pi_native_source_executor(
    *, output_root, envelope, materializer, model, execution_context, harness
):
    return PiSourceTargetDianaExecutor(
        output_root,
        envelope,
        materializer=materializer,
        target=_source_target(model),
        harness=PiSourceTargetConfig(**harness),
        execution_context=execution_context,
    )


def pi_model_identity(*, executor, model):
    """Prove the complete effective Pi binding, including executable aliases."""
    return _model_identity(_target(model), executor, model)


def pi_source_model_identity(*, executor, model):
    return _model_identity(_source_target(model), executor, model)


def _model_identity(target, executor, model):
    expected, actual = asdict(target), asdict(executor.target)
    for value in (expected, actual):
        value["node"] = str(Path(shutil.which(value["node"]) or value["node"]).resolve())
        for key in ("sdk_path", "codex_auth_file"):
            if value[key] is not None:
                value[key] = str(Path(value[key]).resolve())
    if expected != actual:
        raise ValueError(
            "Native Pi executor does not honor the declared target model configuration"
        )
    # A bare executable name and its verified absolute resolution are equivalent;
    # the resolved path remains independently recorded in executor.identity.
    return copy.deepcopy(model)


def pi_training_projection(*, collector, executor):
    project = PiTargetTrainingFeedback(collector, executor)
    return lambda evidence: {"execution": project(SearchTrialFeedback.from_execution(evidence))}


def pi_source_training_projection(*, collector, executor):
    project = PiSourceTargetTrainingFeedback(collector, executor)

    def public(evidence):
        feedback = (
            SearchTrialFeedback.from_execution(evidence)
            if evidence.status == "complete"
            else evidence
        )
        return {"execution": project(feedback)}

    return public


def harness_candidate(
    *, repository, run_id, output, resume, agent, mutable_paths, read_only_context
):
    validate_target_artifact(agent)
    supplied = configuration_candidate(
        repository=repository,
        run_id=run_id,
        output=output,
        resume=resume,
        agent=agent,
        mutable_paths=mutable_paths,
    )
    adapter = supplied["version_adapter"]
    if adapter.candidate_digest(agent) != supplied["baseline"].artifact_digest:
        raise ValueError("Native initial harness changed during resume")
    supplied["artifact_adapter"] = ConfigurationFileAdapter(adapter, validate_target_artifact)
    supplied["read_only_context"] = read_only_context
    return supplied


def source_harness_candidate(
    *,
    repository,
    run_id,
    output,
    resume,
    workspace,
    revision,
    mutable_files,
    model,
    harness,
    read_only_context,
):
    supplied = source_candidate(
        repository=repository,
        run_id=run_id,
        output=output,
        resume=resume,
        workspace=workspace,
        revision=revision,
        mutable_files=mutable_files,
    )
    runner = PiSourceTargetRunner(_source_target(model), PiSourceTargetConfig(**harness))
    adapter = supplied["version_adapter"]
    baseline = adapter.read_config(supplied["baseline"])
    runner.validate_files(baseline.files)
    supplied["artifact_adapter"] = SourceFileAdapter(
        adapter.materializer, lambda tree: runner.validate_files(tree.files)
    )
    supplied["read_only_context"] = read_only_context
    return supplied


def _context(task, native, runtime):
    from importlib.metadata import distributions

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    dependencies = {}
    sites = [
        path for path in runtime.get("software_roots", []) if Path(path).name == "site-packages"
    ]
    installed = {}
    # The worker prepends these exact roots in this order. Do not advertise the
    # controller's packages when native.python names another environment.
    for distribution in distributions(path=sites):
        name = distribution.metadata.get("Name")
        if name:
            installed.setdefault(canonicalize_name(name), distribution.version)
    for declared in task["dependency_requirements"]:
        requirement = Requirement(declared)
        resolved = installed.get(canonicalize_name(requirement.name))
        if resolved is None:
            raise ValueError(f"Native Python environment is missing required dependency {declared}")
        if resolved not in requirement.specifier:
            raise ValueError(f"Native {requirement.name} {resolved} does not satisfy {declared}")
        dependencies[requirement.name] = resolved
    resources = asdict(native)
    resources.pop("python")
    return json.dumps(
        {
            "interface": task["interface"],
            "dependencies": dependencies,
            "runtime_schema": runtime["schema"],
            "resources": resources,
            "public_helpers": sorted(task.get("helper_files", {})),
            "arguments": CANDIDATE_INPUT_CONTRACT,
            "network": "denied",
            "filesystem": "scratch-only writes; explicit public helpers and runtime reads",
            "verifier": "original upstream verifier outside candidate process",
            "output": "complete Python source, without Markdown fences",
        },
        sort_keys=True,
    )


def create_pi_native_program_task(config, context):
    options, execution = config.task["options"], config.execution
    require_keys(options, {"catalog", "benchmark"}, "native EvoX task")
    if not {"catalog", "benchmark"} <= set(options):
        raise ValueError("Native task requires catalog and benchmark")
    kind = config.candidate["kind"]
    candidate = config.candidate["options"]
    if kind not in {"configuration", "source"}:
        raise ValueError("Native Pi requires candidate.kind=configuration or source")
    fields = (
        {"agent", "mutable_paths"}
        if kind == "configuration"
        else {"workspace", "revision", "mutable_files"}
    )
    require_keys(candidate, fields, f"native Pi {kind} candidate")
    if not fields <= set(candidate):
        raise ValueError(f"Native Pi {kind} candidate requires {sorted(fields)}")
    execution_fields = {"native", "task_retries", "max_concurrent"}
    if kind == "source":
        execution_fields.add("harness")
    require_keys(execution["options"], execution_fields, "native execution")
    require_keys(config.acceptance["options"], {"final_audit"}, "native acceptance")
    concurrency = execution["options"].get("max_concurrent", 1)
    if execution["workers"] != 1 or type(concurrency) is not int or concurrency != 1:
        raise ValueError("Native original-verifier composition requires workers=1/max_concurrent=1")
    retries = execution["options"].get("task_retries", 0)
    if type(retries) is not int or retries < 0:
        raise ValueError("Native task_retries must be a nonnegative integer")
    target = (_target if kind == "configuration" else _source_target)(config.models.get("target"))
    harness = None
    if kind == "source":
        settings = execution["options"].get("harness")
        if not isinstance(settings, dict):
            raise ValueError("Source Pi requires execution.options.harness mapping")
        harness = PiSourceTargetConfig(**settings)
    native_values = execution["options"].get("native", {})
    if not isinstance(native_values, dict):
        raise ValueError("Native execution options.native must be a mapping")
    native_values = dict(native_values)
    # Keep the selected virtualenv path: resolving its Python symlink here would
    # silently replace its site-packages with the base interpreter's environment.
    native_values["python"] = _recipe_path(
        native_values.get("python", sys.executable),
        "execution.options.native.python",
        config.base_dir,
    )
    native = NativeProgramConfig(**native_values)
    harness_timeout = (
        3 * target.timeout_seconds
        if kind == "configuration"
        else min(target.timeout_seconds, harness.timeout_seconds)
    )
    minimum = execution["repeats"] * (harness_timeout + native.timeout_seconds + 30)
    if execution["timeout_seconds"] <= minimum:
        raise ValueError(
            "Native evaluation timeout must cover all repeated target/candidate sessions"
        )
    if kind == "configuration":
        paths = candidate["mutable_paths"]
        if (
            not isinstance(paths, list)
            or not paths
            or any(
                not isinstance(path, list)
                or len(path) != 3
                or path[:2] != ["config", "harness"]
                or path[2] not in _HARNESS_FIELDS
                for path in paths
            )
            or len({tuple(path) for path in paths}) != len(paths)
        ):
            raise ValueError("Native mutable_paths must uniquely select declared harness fields")
        agent = candidate["agent"]
        if isinstance(agent, str):
            agent = yaml.load(Path(_path(agent, config.base_dir)).read_text(), Loader=_RecipeLoader)
        setup_name = "harness_candidate"
        setup_values = {"agent": validate_target_artifact(agent), "mutable_paths": paths}
    else:
        setup_name = "source_harness_candidate"
        setup_values = {
            "workspace": _path(candidate["workspace"], config.base_dir),
            "revision": candidate["revision"],
            "mutable_files": candidate["mutable_files"],
            "model": config.models["target"],
            "harness": asdict(harness),
        }
    catalog_path = Path(_path(options["catalog"], config.base_dir))
    catalog = json.loads(catalog_path.read_text())
    if (
        not isinstance(catalog, dict)
        or type(catalog.get("schema_version")) is not int
        or catalog["schema_version"] != 1
    ):
        raise ValueError("Native catalog requires schema_version=1")
    rows = catalog.get("tasks")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Native catalog requires a tasks list")
    names = [row.get("id") for row in rows]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(
        names
    ):
        raise ValueError("Native catalog task IDs must be nonempty and unique")
    matches = [row for row in rows if row["id"] == options["benchmark"]]
    if len(matches) != 1:
        raise ValueError("Selected benchmark is absent from the native catalog")
    task = _asset_paths(matches[0], catalog_path.parent)
    for authority in ("search", "promotion"):
        validate_native_task(task, authority)
    has_audit = "final_held_out" in task.get("mode_bindings", {})
    final_audit = config.acceptance["options"].get("final_audit", has_audit)
    if type(final_audit) is not bool or final_audit != has_audit:
        raise ValueError("Native final_audit must match the benchmark's protected audit binding")
    if final_audit and config.acceptance["promotion"] != "independent":
        raise ValueError("A protected final audit requires independent promotion")
    if final_audit:
        validate_native_task(task, "final_held_out")
    with closing(NativePythonRunner(native)) as candidate_runtime:
        runtime = candidate_runtime.preflight()
    if not context["resume"] or context.get("initializing", False):
        # Catch unusable target runtime/auth before paying for optimizer work.
        # Sealed replay must remain independent of current credential validity.
        if kind == "configuration":
            PiOptimizerSession(target).preflight()
        else:
            PiSourceTargetRunner(target, harness).preflight()
    public_task = EvoXNativeBenchmark().load_tasks({"task": task, "authority": "search"})[0]
    public_context = _context(task, native, runtime)
    read_only_context = {
        "public_task.txt": public_task.problem,
        "execution.txt": public_context,
    }
    if kind == "source":
        read_only_context["source_api.txt"] = json.dumps(
            {
                "entrypoint": harness.entrypoint,
                "module_contract": (
                    "ESM default async function ({input, createSession, submit, log})"
                ),
                "input.problem": (
                    "Public benchmark problem followed by the generated-Python execution contract"
                ),
                "createSession": {
                    "arguments": (
                        "Only {systemPrompt: nonempty string, tools: Pi custom-tool array}"
                    ),
                    "returns": (
                        "Actual pinned Pi SDK AgentSession; await session.prompt(text) "
                        "to run model turns"
                    ),
                    "tools": (
                        "Candidate-owned Pi tool definitions and execute functions; "
                        "no extra host permissions"
                    ),
                    "fixed_by_broker": [
                        "provider",
                        "model",
                        "thinking_level",
                        "credentials",
                        "network endpoint",
                    ],
                },
                "submit": (
                    "await submit(completePythonSource) exactly once after at least one real "
                    "brokered model invocation; return only after it is acknowledged"
                ),
                "log": "Debug-only text; never a score or authoritative model-call receipt",
                "modules": (
                    "ESM .mjs/.js and relative sibling imports; no TypeScript/JSX, package "
                    "manifests or dependency installation"
                ),
                "permissions": (
                    "No direct network, host filesystem, evaluator/private reads, process "
                    "spawning or credential access; scratch-only writes"
                ),
                "solver_execution": (
                    "Submitted Python runs later in the separate native solver sandbox and "
                    "original verifier; source harness cannot score itself"
                ),
                "limits": asdict(harness),
                "effective_whole_harness_timeout_seconds": min(
                    target.timeout_seconds, harness.timeout_seconds
                ),
                "model_tool_budget": (
                    "Counts provider-observed toolCall blocks, not ordinary local JavaScript "
                    "function calls"
                ),
            },
            sort_keys=True,
        )
    module = __name__
    executor = {
        "factory": module
        + (":pi_native_executor" if kind == "configuration" else ":pi_native_source_executor"),
        "kwargs": {"execution_context": public_context},
        "inject": {"output_root": "output_root", "envelope": "envelope", "model": "model"},
    }
    model_identity = {
        "factory": module
        + (":pi_model_identity" if kind == "configuration" else ":pi_source_model_identity"),
        "inject": {"executor": "executor", "model": "model"},
    }
    if kind == "source":
        executor["kwargs"]["harness"] = asdict(harness)
        executor["inject"]["materializer"] = "materializer"

    def leaf(authority, *, training=False):
        envelope = EvaluationEnvelope(
            {
                "benchmark_name": "evox_native",
                "benchmark_config": {"task": task, "authority": authority},
                "scorer_name": "evox_native",
                "scorer_config": {"native": asdict(native), "runtime_identity": runtime},
                "max_concurrent": 1,
                "task_retries": retries,
                "num_samples": execution["repeats"],
            },
            imports=("alphadiana.benchmarks.evox.benchmark", "alphadiana.benchmarks.evox.scorer"),
            credential_env={"api_key": target.api_key_env} if target.api_key_env else {},
            timeout_seconds=execution["timeout_seconds"],
        )
        spec = {
            "envelope": json.loads(json.dumps(asdict(envelope))),
            "executor": executor,
            "model_identity": model_identity,
        }
        if training:
            spec["projection"] = {
                "factory": module
                + (
                    ":pi_training_projection"
                    if kind == "configuration"
                    else ":pi_source_training_projection"
                ),
                "inject": {"collector": "collector", "executor": "executor"},
            }
        return spec

    data = config.data
    data["task"]["adapter"] = "diana"
    data["task"]["options"] = {
        "splits": {
            "train": {public_task.task_id: leaf("search", training=True)},
            "selection": {public_task.task_id: leaf("search")},
        }
    }
    if config.acceptance["promotion"] == "independent":
        data["task"]["options"]["promotion"] = leaf("promotion")
    if final_audit:
        data["task"]["options"]["final_audit"] = leaf("final_held_out")
    data["candidate"]["options"] = {
        "setup": {
            "factory": module + ":" + setup_name,
            "kwargs": {
                **setup_values,
                "read_only_context": read_only_context,
            },
            "inject": {
                "repository": "repository",
                "run_id": "run_id",
                "output": "output",
                "resume": "resume",
            },
        }
    }
    data["execution"]["options"] = {}
    data["acceptance"]["options"] = {}
    expanded = parse_pipeline_config(data, base_dir=config.base_dir)
    result = create_diana_task(
        expanded, {**context, "config": expanded, "model": expanded.models["target"]}
    )
    result.identity["native_recipe"] = {
        "catalog_path": str(catalog_path),
        "catalog_digest": digest(catalog),
        "benchmark": options["benchmark"],
        "runtime": runtime,
    }
    return result

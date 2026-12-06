"""Bounded GEPA, AFlow and Meta-Harness composition over pinned Diana artifacts.

Usage: python -m alphacore_cli.improvement.optimize CONFIG --output NEW_DIRECTORY
"""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.source import SourceMutationPolicy, SourceSelector
from alphahebe.integrations.diana.benchmarks.ale_bench import bind_pi_ale_workspace
from alphahebe.integrations.diana.harnesses.pi_workflow import (
    PI_WORKFLOW_KEY,
    PiWorkflowArtifactAdapter,
    PiWorkflowDianaExecutor,
    split_pi_workflow_agent,
)
from alphahebe.integrations.diana.optimization.runtime_presets import load_optimizer_config
from alphahebe.integrations.diana.optimization.search_feedback import (
    FEEDBACK_PROJECTION_VERSION,
    TrainingFeedback,
)
from alphahebe.integrations.diana.runtime.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs import RunRepository
from alphahebe.runs.budget import RunBudget, RunBudgetLedger
from alphahebe.runs.operations import export_artifact
from alphahebe.runs.search_journal import SearchJournal


def _plain_mapping(value):
    """Convert persisted immutable mappings to ordinary JSON-shaped values."""
    if isinstance(value, Mapping):
        return {key: _plain_mapping(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_mapping(item) for item in value]
    return value


def _envelopes(config):
    artifact = config.get("artifact")
    agent = artifact.get("agent") if isinstance(artifact, Mapping) else None
    envelopes = []
    for name in ("search", "promotion"):
        envelope = config[name]
        if isinstance(agent, Mapping) and isinstance(agent.get("config"), Mapping):
            configuration = bind_pi_ale_workspace(
                envelope["configuration"],
                agent_name=agent.get("name"),
                agent_config=agent["config"],
            )
            envelope = {**envelope, "configuration": configuration}
        envelopes.append(EvaluationEnvelope(**envelope))
    search, promotion = envelopes
    if promotion.provenance_mode != "verified":
        raise ValueError("Protected promotion requires verified provenance")
    if search.configuration["benchmark_name"] != promotion.configuration["benchmark_name"]:
        raise ValueError("Search and promotion must evaluate the same benchmark family")
    name = search.configuration["benchmark_name"]
    if name == "custom":
        # Explicit custom task lists keep split isolation provable before any
        # candidate/model runs. Programmatic executor APIs retain other benchmarks.
        task_sets = []
        for envelope in envelopes:
            tasks = envelope.configuration["benchmark_config"]["problems"]
            task_sets.append(({row["id"] for row in tasks}, {row["problem"] for row in tasks}))
        if any(a & b for a, b in zip(task_sets[0], task_sets[1], strict=True)):
            raise ValueError("Search and promotion tasks must have disjoint IDs and problems")
    elif name == "ale_bench":
        _ale_bench_split(search, promotion)
    elif name == "evox_problems":
        _evox_problems_split(search, promotion)
    elif name == "evox_native":
        from alphahebe.integrations.diana.benchmarks.native_circle import validate_envelopes

        validate_envelopes(search.configuration, promotion.configuration)
    elif name == "frontier_cs":
        _frontier_cs_split(search, promotion)
    elif name == "sky_harbor":
        _harbor_split(search, promotion)
    elif name == "hle_verified":
        raise ValueError(
            "HLE-Verified keeps its protected final-audit role; it cannot drive "
            "optimization search or promotion selection"
        )
    else:
        raise ValueError(
            f"Benchmark {name!r} has no frozen optimization split; ALE-Bench uses "
            "public/private seed modes and EvoX problems use train/test modes"
        )
    return envelopes


def _ale_bench_split(search, promotion):
    for envelope in (search, promotion):
        if not isinstance(envelope.configuration.get("benchmark_config"), Mapping):
            raise ValueError("ALE-Bench envelopes require benchmark_config")
    if dict(search.configuration["benchmark_config"]) != dict(
        promotion.configuration["benchmark_config"]
    ):
        raise ValueError("ALE-Bench search and promotion must load the same problem set")
    for envelope in (search, promotion):
        if not isinstance(envelope.configuration.get("scorer_config"), Mapping):
            raise ValueError("ALE-Bench envelopes require a mapping scorer_config")
    modes = {
        authority: envelope.configuration.get("scorer_config").get("evaluation_mode")
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    if modes != {"search": "public", "promotion": "private"}:
        raise ValueError(
            "ALE-Bench optimization requires public-seed search and private-seed promotion"
        )


def _frontier_cs_split(search, promotion):
    bindings = []
    inventories = []
    for envelope in (search, promotion):
        declared = envelope.configuration.get("benchmark_config")
        if not isinstance(declared, Mapping):
            raise ValueError("Frontier-CS envelopes require benchmark_config")
        config = dict(declared)
        ids = config.pop("problem_ids", None)
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or any(type(task_id) is not int or task_id < 0 for task_id in ids)
            or len(ids) != len(set(ids))
        ):
            raise ValueError("Frontier-CS requires a frozen list of distinct numeric IDs")
        bindings.append(config)
        inventories.append(set(ids))
    if bindings[0] != bindings[1] or inventories[0] & inventories[1]:
        raise ValueError("Frontier-CS needs the same assets and disjoint problem IDs")


def _harbor_split(search, promotion):
    inventories = []
    for envelope in (search, promotion):
        declared = envelope.configuration.get("benchmark_config")
        tasks = declared.get("tasks") if isinstance(declared, Mapping) else None
        if (
            not isinstance(tasks, (list, tuple))
            or not tasks
            or any(
                not isinstance(task, Mapping)
                or not isinstance(task.get("id"), str)
                or not task["id"].strip()
                or not isinstance(task.get("task_tree_sha256"), str)
                or not task["task_tree_sha256"]
                for task in tasks
            )
        ):
            raise ValueError("Harbor requires task IDs and frozen task tree digests")
        inventories.append(
            ({task["id"] for task in tasks}, {task["task_tree_sha256"] for task in tasks})
        )
    if any(left & right for left, right in zip(*inventories, strict=True)):
        raise ValueError("Harbor search and promotion need disjoint task IDs and assets")


def _evox_problems_split(search, promotion):
    def normalized(envelope):
        if not isinstance(envelope.configuration.get("benchmark_config"), Mapping):
            raise ValueError("EvoX envelopes require benchmark_config")
        config = dict(envelope.configuration["benchmark_config"])
        if "repository_path" not in config or "revision" not in config:
            raise ValueError("EvoX envelopes require a pinned repository_path and revision")
        problems = config.get("problems")
        if not isinstance(problems, (list, tuple)) or not problems:
            raise ValueError("EvoX envelopes require a non-empty problems list")
        entries = []
        seen = set()
        for item in problems:
            if not isinstance(item, Mapping) or not item.get("id"):
                raise ValueError("EvoX problem entries require a non-empty id")
            if item.get("mode") not in {"train", "test"}:
                raise ValueError(f"EvoX problem {item.get('id')!r} needs mode train or test")
            if item["id"] in seen:
                raise ValueError(f"EvoX problem {item['id']!r} repeats within one envelope")
            seen.add(item["id"])
            entries.append({key: value for key, value in item.items() if key != "mode"})
        config["problems"] = entries
        return config

    # The whole benchmark configuration except problem modes must match, so
    # the authorities materialize identical tasks; only modes may diverge.
    configurations = {
        authority: normalized(envelope)
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    roots = {
        authority: (config["repository_path"], config["revision"])
        for authority, config in configurations.items()
    }
    if roots["search"] != roots["promotion"]:
        raise ValueError("EvoX search and promotion must use the same pinned checkout")
    if configurations["search"] != configurations["promotion"]:
        raise ValueError("EvoX search and promotion must cover the same problem definitions")
    modes = {
        authority: {item["mode"] for item in envelope.configuration["benchmark_config"]["problems"]}
        for authority, envelope in (("search", search), ("promotion", promotion))
    }
    if modes != {"search": {"train"}, "promotion": {"test"}}:
        raise ValueError("EvoX optimization requires train-mode search and test-mode promotion")


OPTIMIZER_OPTION_FIELDS = {
    "textgrad": frozenset({"steps", "batch_size", "budget", "reflection", "engine"}),
    "skillopt": frozenset({"steps", "batch_size", "budget", "reflection", "engine"}),
    "gepa": frozenset({"steps", "budget", "engine", "reflection", "diagnosis", "feedback"}),
    "meta_harness": frozenset({"iterations", "objective", "proposer", "diagnosis"}),
    "aflow": frozenset(
        {
            "root",
            "reflection",
            "mutable_paths",
            "rounds",
            "sample",
            "validation_rounds",
            "check_convergence",
            "proposal_attempt_limit",
            "execution_mode",
        }
    ),
}
"""The single authority for per-method optimizer option keys."""


def _task_inventory(configuration):
    if configuration["benchmark_name"] == "evox_native":
        return [configuration["benchmark_config"]["task_id"]]
    key = {
        "ale_bench": "problem_ids",
        "frontier_cs": "problem_ids",
        "sky_harbor": "tasks",
    }.get(configuration["benchmark_name"], "problems")
    return configuration["benchmark_config"].get(key, [])


def validate_run_budget(config, envelopes=None):
    """Resolve actual sample units and reserve capacity for independent promotion."""
    budget = RunBudget.from_config(config.get("run_budget", {}))
    unused = {"reflection_calls"} if config["method"] == "meta_harness" else {"proposer_calls"}
    if config["optimizer"].get("diagnosis") is None:
        unused.add("diagnostics")
    if any(getattr(budget, name) is not None for name in unused):
        raise ValueError(f"This composition does not consume run_budget fields {sorted(unused)}")
    envelopes = _envelopes(config) if envelopes is None else envelopes
    counts = []
    for authority, envelope in zip(("search", "promotion"), envelopes, strict=True):
        evaluation = envelope.configuration
        tasks = _task_inventory(evaluation)
        if not isinstance(tasks, (list, tuple)) or not tasks:
            raise ValueError("Outer run accounting requires an explicit frozen task inventory")
        retries = evaluation.get("task_retries")
        if type(retries) is not int or retries < 0:
            raise ValueError("Outer run accounting requires explicit nonnegative task_retries")
        count = len(tasks) * evaluation.get("num_samples", 1) * (retries + 1)
        count *= config.get("solution_rounds", 1)
        counts.append(count)
        limit = getattr(budget, authority + "_measurements")
        minimum = count * (2 if authority == "promotion" else 1)
        if limit is not None and limit < minimum:
            raise ValueError(f"run_budget.{authority}_measurements cannot cover required capacity")
    if budget.wall_seconds is not None and config["optimizer"].get("diagnosis") is not None:
        raise ValueError(
            "AdaMAST diagnosis has no cancellable deadline port for a hard run wall cap"
        )
    return budget, counts


def run(
    config: dict,
    output: Path,
    *,
    resume: bool = False,
    reflection=None,
    proposer=None,
    recovery_binding=None,
    recover=False,
    recovery_preflight=False,
):
    """Run a frozen composition; injected models support deterministic contract tests."""
    allowed = {"method", "artifact", "search", "promotion", "optimizer", "max_trials", "acceptance"}
    optional = {"run_id", "run_budget", "runtime_preset", "solution_rounds", "solution_start"}
    required = {"method", "artifact", "search", "optimizer", "max_trials"}
    if set(config) - allowed - optional or not required <= set(config):
        raise ValueError("Expected method, artifact, search, optimizer and max_trials")
    if "runtime_preset" in config and (
        not isinstance(config["runtime_preset"], dict)
        or set(config["runtime_preset"]) != {"settings", "digest"}
        or digest(config["runtime_preset"]["settings"]) != config["runtime_preset"]["digest"]
    ):
        raise ValueError("Resolve runtime_preset with load_optimizer_config or run_file before run")
    if config["method"] not in OPTIMIZER_OPTION_FIELDS:
        raise ValueError("Expected a gepa, aflow or meta_harness method")
    acceptance = config.get("acceptance", {"promotion": "enabled"})
    if (
        not isinstance(acceptance, dict)
        or set(acceptance) != {"promotion"}
        or acceptance["promotion"] not in {"enabled", "disabled"}
    ):
        raise ValueError("acceptance must contain promotion=enabled or promotion=disabled")
    if "solution_start" in config and "solution_rounds" not in config:
        from alphahebe.integrations.diana.optimization.ale_evolution import validate_ale_evolution

        validate_ale_evolution(config)
    if "solution_rounds" in config:
        from alphahebe.integrations.diana.optimization.math_evolution import validate_math_evolution

        validate_math_evolution(config)
    if acceptance["promotion"] == "disabled":
        return _run_public(
            config,
            output,
            resume=resume,
            proposer=proposer,
            recovery_binding=recovery_binding,
            recover=recover,
            recovery_preflight=recovery_preflight,
        )
    if recovery_binding is not None or recover or recovery_preflight:
        raise ValueError("Recovery transition requires public-only execution")
    if "run_id" in config and (not isinstance(config["run_id"], str) or config["run_id"] == ""):
        raise ValueError("Optional run_id must be a non-empty string")
    option_fields = OPTIMIZER_OPTION_FIELDS[config["method"]]
    if (
        config["method"] == "aflow"
        and isinstance(config["optimizer"], dict)
        and "diagnosis" in config["optimizer"]
    ):
        raise ValueError("diagnosis is supported only for GEPA and Meta-Harness")
    if not isinstance(config["optimizer"], dict) or set(config["optimizer"]) - option_fields:
        raise ValueError("Unknown optimizer options")
    if config["optimizer"].get("feedback", "traces") not in ("traces", "score_only"):
        raise ValueError("GEPA feedback must be traces or score_only")
    agent = config["artifact"].get("agent", {})
    pi_workflow = PI_WORKFLOW_KEY in agent.get("config", {})
    if pi_workflow:
        if config["method"] != "aflow":
            raise ValueError("Pi workflow artifacts require AFlow on a Pi target")
        split_pi_workflow_agent(agent)
    if config["method"] == "aflow":
        if not isinstance(config["optimizer"].get("root"), str) or not config["optimizer"]["root"]:
            raise ValueError("AFlow requires an explicit trusted upstream root")
        from alphahebe.optimization.methods.text.aflow.optimizer import (
            validate_options as validate_aflow_options,
        )

        validate_aflow_options(
            **{
                key: value
                for key, value in config["optimizer"].items()
                if key not in {"root", "reflection", "mutable_paths"}
            }
        )
        if resume and config["optimizer"].get("execution_mode") == "steps":
            raise ValueError("AFlow component steps resume is unsupported before dispatch")
        _aflow_policy(config["optimizer"].get("mutable_paths"), pi_workflow=pi_workflow)
    diagnosis = None
    if "diagnosis" in config["optimizer"]:
        from alphahebe.integrations.diana.optimization.diagnosis import diagnosis_configuration

        diagnosis = diagnosis_configuration(config["optimizer"]["diagnosis"])
    if config["method"] in {"textgrad", "skillopt"}:
        from alphahebe.integrations.diana.optimization.prompt_workflow import validate_options

        validate_options(config["method"], config["optimizer"])
        if reflection is None and not config["optimizer"].get("reflection"):
            raise ValueError("Prompt bridge requires an explicit reflection binding")
        if resume:
            raise ValueError("TextGrad/SkillOpt Diana resume is unsupported before dispatch")
        search = config["search"]["configuration"]
        inventory = _task_inventory(search)
        if len(inventory) != 1 or search.get("num_samples", 1) != 1:
            raise ValueError("Prompt bridge requires one frozen search problem and one sample")
        if set(config["optimizer"].get("engine", {})) & {"run_dir", "resume"}:
            raise ValueError("Prompt bridge does not support external state or resume")
    envelopes = _envelopes(config)
    if "run_budget" in config:
        validate_run_budget(config, envelopes)
    budget = TrialBudget(config["max_trials"])
    output = Path(output).resolve()
    if resume and not output.is_dir():
        raise FileNotFoundError("Resume output is missing")
    if resume:
        # Reject before touching anything: symlinked containers or gated files
        # would redirect the entire durable state of another output, and each
        # missing record makes the resume impossible anyway. The stat calls
        # below need search permission, so refuse unreadable containers first.
        for container in (output, output / "history", output / "private"):
            if container.exists() and not os.access(container, os.R_OK | os.X_OK):
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        if (output / "history").is_symlink() or (output / "private").is_symlink():
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        required_records = (
            ("history/run.sqlite3", "an existing run history"),
            ("private/history-access", "the original output's access token"),
            ("private/baseline.json", "the original output's baseline record"),
            ("private/search-calls.json", "the original output's call journals"),
            ("private/promotion-calls.json", "the original output's call journals"),
            ("private/method-calls.json", "the original output's call journals"),
            *(
                (("private/run-budget.json", "the original run budget"),)
                if "run_budget" in config
                else ()
            ),
        )
        for relative, description in required_records:
            record = output / relative
            if not record.is_file():
                raise FileNotFoundError(f"Resume requires {description}; rerun into a fresh output")
        # The history database is mutated in place; a hard link shares its
        # storage with another tree, so resuming would write past this lock.
        if (output / "history" / "run.sqlite3").stat().st_nlink != 1:
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        # Everything this run may write must be absent or of the right kind,
        # and nothing anywhere in the tree may be a symlink: both would
        # redirect new durable state past this output's lock.
        for relative in (
            "private/search.json",
            "private/promotion.json",
            "private/search-result.json",
            "summary.json",
            "experiment.json",
        ):
            path = output / relative
            if path.exists() and not path.is_file():
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        for relative in (
            "selected",
            "history/blobs",
            "private/search",
            "private/promotion",
            "private/proposer",
            "private/aflow",
        ):
            path = output / relative
            if path.exists() and not path.is_dir():
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
        if not os.access(output, os.R_OK):
            raise FileNotFoundError(
                "Resume requires the original output tree; rerun into a fresh output"
            )
        for path in output.rglob("*"):
            # rglob silently skips unlistable directories, so an unreadable
            # directory would hide symlinks from this sweep; listing also needs
            # search permission for the lstat calls below to succeed.
            if path.is_symlink() or (path.is_dir() and not os.access(path, os.R_OK | os.X_OK)):
                raise FileNotFoundError(
                    "Resume requires the original output tree; rerun into a fresh output"
                )
    _validate_model_bindings(config, reflection=reflection)
    output.mkdir(parents=True, exist_ok=resume, mode=0o700)
    lock_path = output / ".lock"
    if lock_path.is_symlink() or (lock_path.exists() and not lock_path.is_file()):
        raise RuntimeError("Optimization lock path is not a regular file")
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Optimization run is already owned by another process") from exc
        return _run_locked(
            config, output, envelopes, budget, resume, reflection, proposer, diagnosis
        )


def validate_public_search(config):
    """Resolve a same-task search protocol without creating a run or model."""
    if config["method"] != "meta_harness":
        raise ValueError("public-only evaluation supports only meta_harness")
    if config.get("acceptance", {}).get("promotion") != "disabled":
        raise ValueError("public-only runner requires acceptance.promotion=disabled")
    if "promotion" in config:
        raise ValueError("public-only config must not contain a promotion envelope")
    if "run_budget" in config:
        raise ValueError("public-only evaluation does not support a promotion run budget")
    if not isinstance(config.get("optimizer"), dict):
        raise ValueError("public-only optimizer settings must be a mapping")
    envelope = EvaluationEnvelope(**config["search"])
    configuration = envelope.configuration
    math_evolution = "solution_rounds" in config
    if math_evolution:
        from alphahebe.integrations.diana.optimization.math_evolution import validate_math_evolution

        validate_math_evolution(config)
        revision_search = False
        public_seed_count = None
    else:
        if (
            configuration.get("benchmark_name") != "ale_bench"
            or configuration.get("scorer_name") != "ale_bench"
        ):
            raise ValueError("public-only protocol is fixed to ALE-Bench")
        benchmark = configuration.get("benchmark_config", {})
        revision_search = configuration.get("ale_feedback") is not None
        if revision_search and (
            config.get("artifact", {}).get("agent", {}).get("name") != "pi"
            or config["artifact"]["agent"]["config"].get("runtime", "podman") != "podman"
        ):
            raise ValueError("ALE revision search requires the native Pi Podman target")
        problem_ids = benchmark.get("problem_ids")
        if (
            not isinstance(problem_ids, (list, tuple))
            or len(problem_ids) != 1
            or not isinstance(problem_ids[0], str)
            or not problem_ids[0].strip()
        ):
            raise ValueError("public-only protocol requires one explicit ALE problem")
        if revision_search and benchmark.get("lite_version") is not False:
            raise ValueError("ALE revision search requires one full-split problem")
        if (
            benchmark.get("code_language") != "cpp20"
            or str(benchmark.get("judge_version")) != "202301"
        ):
            raise ValueError("public-only protocol requires C++20 and judge_version 202301")
        if configuration.get("scorer_config", {}).get("evaluation_mode") != (
            "private" if revision_search else "public"
        ):
            raise ValueError("public-only protocol requires ALE-Bench public scoring")
        if configuration.get("num_samples", 1) != 1:
            raise ValueError("public-only protocol requires one sample per public evaluation")
        public_seed_count = 5 if bool(benchmark.get("lite_version", True)) else 50
    _validate_model_bindings(config, reflection=None)
    options = config["optimizer"]
    proposer_settings = options.get("proposer", {})
    if proposer_settings.get("kind", "codex") not in {"pi", "codex", "codex_remote"}:
        raise ValueError("public-only protocol requires a Pi or Codex proposer")
    return envelope, math_evolution, revision_search, public_seed_count


def _run_public(
    config: dict,
    output: Path,
    *,
    resume: bool = False,
    proposer=None,
    recovery_binding=None,
    recover=False,
    recovery_preflight=False,
):
    """Run same-task Meta-Harness without an independent promotion search."""
    envelope, math_evolution, revision_search, public_seed_count = validate_public_search(config)
    if recovery_preflight and (not recover or not resume):
        raise ValueError("Recovery preflight requires an existing explicit recovery")
    if recover and not resume:
        raise ValueError("Automatic recovery requires an existing resumed run")
    if recovery_binding is not None and (not resume or not (revision_search or math_evolution)):
        raise ValueError("Recovery transition requires resumed ALE or math search")
    if recovery_binding is not None and not isinstance(recovery_binding, dict):
        raise ValueError("Recovery transition binding must be a mapping")
    options = config["optimizer"]
    proposer_settings = options.get("proposer", {})
    budget = TrialBudget(config["max_trials"])
    output = Path(output).resolve()
    if resume and not output.is_dir():
        raise FileNotFoundError("Resume output is missing")
    if not resume and output.exists():
        raise FileExistsError("Output already exists; use a fresh public-only run directory")
    output.mkdir(parents=True, exist_ok=resume, mode=0o700)
    lock_path = output / ".lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Optimization run is already owned by another process") from exc
        private = output / "private"
        private.mkdir(exist_ok=True, mode=0o700)
        access_path = private / "history-access"
        if not resume:
            with access_path.open("x") as stream:
                access_path.chmod(0o600)
                stream.write(secrets.token_hex(32))
        elif not access_path.is_file():
            raise FileNotFoundError("Resume requires the original public history access token")
        access_token = access_path.read_text()
        repository = RunRepository(output / "history", protected_access_token=access_token)
        run_id = config.get("run_id") or config["method"]
        artifact = config["artifact"]
        if (
            set(artifact) - {"edit_scope"}
            != {"kind", "workspace", "revision", "entrypoint", "agent"}
            or artifact["kind"] != "source"
        ):
            raise ValueError("Public Meta-Harness requires a single source artifact")
        from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
        from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter

        policy = SourceMutationPolicy(
            frozenset({SourceSelector(artifact["entrypoint"], "replace_file")})
        )
        from alphahebe.integrations.diana.harnesses.harness_bundle import (
            HarnessBundleArtifactAdapter,
        )

        full_harness = artifact.get("edit_scope") == "full_harness"
        if artifact.get("edit_scope", "entrypoint") not in {"entrypoint", "full_harness"}:
            raise ValueError("Unknown Meta-Harness edit scope")
        if artifact["entrypoint"].endswith(".json") != full_harness:
            raise ValueError("JSON harness bundles require explicit full_harness edit scope")
        adapter_type = HarnessBundleArtifactAdapter if full_harness else SourceArtifactAdapter
        adapter = adapter_type(
            repository,
            run_id,
            revision=artifact["revision"],
            policy=policy,
            method_id=config["method"],
        )
        executor_type = HarnessSourceDianaExecutor
        executor_options = {}
        if revision_search and "solution_start" in config:
            from alphahebe.integrations.diana.optimization.ale_evolution import (
                ALESourceEvolutionExecutor,
            )

            executor_type = ALESourceEvolutionExecutor
            executor_options["solution_start"] = config["solution_start"]
        if math_evolution:
            from alphahebe.integrations.diana.optimization.math_evolution import (
                MathEvolutionExecutor,
            )

            executor_type = MathEvolutionExecutor
            executor_options["rounds"] = config["solution_rounds"]
            executor_options["solution_start"] = config.get("solution_start", "original")

            if recover:
                executor_options["recover_failures"] = True
        executor = executor_type(
            private / "search",
            envelope,
            materializer=adapter.materializer,
            agent=artifact["agent"],
            entrypoint=artifact["entrypoint"],
            **executor_options,
        )
        if proposer is None:
            from alphahebe.integrations.pi.proposer import PiCodeProposer
            from alphahebe.integrations.providers.codex import CodexProposer

            proposer_options = {
                key: value for key, value in proposer_settings.items() if key != "kind"
            }
            kind = proposer_settings.get("kind", "codex")
            if kind == "pi" and artifact["agent"]["name"] in {"pi", "opencode"}:
                proposer_options["api_reference"] = artifact["agent"]["name"]
            from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer

            provider = {
                "pi": PiCodeProposer,
                "codex": CodexProposer,
                "codex_remote": RemoteCodexProposer,
            }[kind]
            proposer = provider(
                workspace=private / "proposer",
                **proposer_options,
            )
        identity = {
            "config_digest": digest(config),
            "method": config["method"],
            "search": executor.identity,
            "proposer": proposer.identity,
            "acceptance": {"promotion": "disabled"},
            "search_feedback_projection_version": FEEDBACK_PROJECTION_VERSION,
        }
        if resume:
            from alphahebe.runs import UnknownRecordError

            try:
                saved_run = repository.get_run(run_id)
            except UnknownRecordError as exc:
                raise ValueError(f"Resume target run {run_id!r} not found") from exc
            old_identity = _plain_mapping(saved_run.manifest)
            if recovery_preflight:
                if not recover:
                    raise ValueError("Recovery preflight requires explicit recovery")
                from alphahebe.integrations.diana.optimization.identity_transition import (
                    validate_code_transition,
                )

                if digest(old_identity) != digest(identity):
                    validate_code_transition(
                        old_identity,
                        identity,
                        {
                            "schema": "alphahebe.diana.code-transition.v1",
                            "old_identity_digest": digest(old_identity),
                            "new_identity_digest": digest(identity),
                        },
                    )
                return {
                    "status": "recovery_validated",
                    "run_id": run_id,
                    "original_identity": digest(old_identity),
                    "recovery_identity": digest(identity),
                    "runtime": executor.runtime,
                    "scientific_dispatch": False,
                }
            if recover and recovery_binding is None and old_identity != identity:
                recovery_binding = {
                    "schema": "alphahebe.diana.code-transition.v1",
                    "old_identity_digest": digest(old_identity),
                    "new_identity_digest": digest(identity),
                }
            if recovery_binding is not None:
                if math_evolution:
                    from alphahebe.integrations.diana.optimization.identity_transition import (
                        validate_code_transition,
                    )

                    if recover and "transition" not in recovery_binding:
                        validate_code_transition(old_identity, identity, recovery_binding)
                    else:
                        validate_code_transition(
                            old_identity, identity, recovery_binding["transition"]
                        )
                    recovery_new_identity = identity
                else:
                    from alphahebe.integrations.diana.optimization.identity_transition import (
                        bind_public_recovery,
                    )

                    bind_public_recovery(private, old_identity, identity, recovery_binding)
                identity = old_identity
            elif old_identity != identity:
                raise ValueError("Public-only resume identity changed")
        repository.create_run(run_id, identity)
        if resume:
            baseline_id = json.loads((private / "baseline.json").read_text())["version"]
            baseline = repository.get_version(baseline_id)
        else:
            source = adapter.materializer.load(artifact["workspace"])
            if not full_harness and set(source.files) != {artifact["entrypoint"]}:
                raise ValueError("Pi optimization requires a single self-contained extension tree")
            baseline = adapter.seed(artifact["workspace"])
            write_json(private / "baseline.json", {"version": baseline.version_id})
        envelope_path = private / "search.json"
        if envelope_path.exists() and json.loads(envelope_path.read_text()) != json.loads(
            json.dumps(asdict(envelope))
        ):
            raise ValueError("Persisted public evaluation envelope changed")
        write_json(envelope_path, asdict(envelope))
        journal = SearchJournal(private / "search-calls.json", identity, resume=resume)
        if recover and math_evolution:
            from alphahebe.integrations.diana.optimization.automatic_recovery import (
                math_recovery_binding,
            )

            recovery_new_identity = {
                **identity,
                "search": executor.identity,
            }
            recovery_binding = math_recovery_binding(
                private, repository, run_id, executor, old_identity, recovery_new_identity
            )
            if recovery_binding is None and old_identity != recovery_new_identity:
                from alphahebe.integrations.diana.optimization.identity_transition import (
                    bind_public_recovery,
                )

                bind_public_recovery(
                    private,
                    old_identity,
                    recovery_new_identity,
                    {
                        "schema": "alphahebe.diana.code-transition.v1",
                        "old_identity_digest": digest(old_identity),
                        "new_identity_digest": digest(recovery_new_identity),
                    },
                )
        linked_recovery = None
        if math_evolution and recovery_binding is not None:
            from alphahebe.integrations.diana.optimization.math_continuation import (
                recover_failed_math_block,
            )

            linked_recovery = recover_failed_math_block(
                private=private,
                repository=repository,
                run_id=run_id,
                version=baseline,
                executor=executor,
                journal=journal,
                old_identity=old_identity,
                new_identity=recovery_new_identity,
                binding=recovery_binding,
            )
        if recover and math_evolution:
            from alphahebe.integrations.diana.optimization.automatic_recovery import (
                registered_recoveries,
            )

            linked_recovery = registered_recoveries(
                private, old_identity, repository=repository, run_id=run_id
            )
        collector = JournalEvidenceCollector(
            RepositoryEvidenceCollector(
                DianaEvidenceCollector(repository, executor),
                repository,
                run_id=run_id,
                authority="search",
                envelope=executor.identity,
            ),
            journal,
            repository,
            run_id,
            "search",
            access_token=None,
            attempts_per_sample=envelope.configuration.get("task_retries", 0) + 1,
            linked_recovery=linked_recovery,
            reconcile_failed_search=recover and math_evolution,
        )
        from alphahebe.integrations.bindings.source_search import SourceFileAdapter
        from alphahebe.integrations.diana.benchmarks.ale_bench import (
            PiALEMetaHarnessFeedback,
            RevisionSearchFeedback,
        )
        from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer

        feedback_type = RevisionSearchFeedback if revision_search else PiALEMetaHarnessFeedback
        if math_evolution:
            from alphahebe.integrations.diana.optimization.math_evolution import (
                MathEvolutionFeedback,
            )

            feedback_type = MathEvolutionFeedback
        feedback = feedback_type(collector, executor)
        method_journal = SearchJournal(private / "method-calls.json", identity, resume=resume)
        from alphahebe.integrations.diana._internal.harness_hooks import harness_proposal_objective
        from alphahebe.integrations.diana.harnesses.harness_bundle import HarnessBundleFileAdapter

        method = MetaHarnessOptimizer(
            artifact_adapter=(
                HarnessBundleFileAdapter(adapter)
                if full_harness
                else SourceFileAdapter(adapter.materializer)
            ),
            proposer=proposer,
            objective=harness_proposal_objective(
                options["objective"], artifact["agent"]["name"], edit_scope="full_harness"
            )
            if full_harness
            else options["objective"],
            iterations=options.get("iterations", 1),
            journal=method_journal,
            reconcile_proposal=getattr(proposer, "reconcile", None) if resume else None,
            feedback=feedback,
            candidate_check=executor.candidate_effect if revision_search else None,
            reconcile_candidate_effect=(
                executor.candidate_effect
                if revision_search and recovery_binding is not None
                else None
            ),
            allow_unscored_baseline=revision_search or math_evolution,
        )
        result = WorkflowOptimizationController(
            method,
            adapter,
            budget=budget,
            mutation_policy=policy,
            search_collector=collector,
            promotion_collector=None,
            public_only=True,
            allow_unscored_baseline=revision_search or math_evolution,
            repository=repository,
            run_id=run_id,
        ).run(baseline)
        journal.finish()
        snapshot = {
            "method": config["method"],
            "run_id": run_id,
            "evaluation_mode": "public",
            "promotion": "disabled",
            "search_record": dict(result.proposal.search_record) if result.proposal else {},
            "mutation_record": dict(result.proposal.mutation_record) if result.proposal else {},
            "call_journals": {
                journal.path.name: digest(journal.state),
                method_journal.path.name: digest(method_journal.state),
            },
        }
        write_json(private / "search-result.json", snapshot)
        repository.link_method_checkpoint(
            run_id=run_id,
            method_id=config["method"],
            checkpoint_ref="private/search-result.json",
            checkpoint_digest=digest(snapshot),
            repository_high_water_mark=repository.high_water_mark(run_id),
        )
        selected_path = output / "selected"
        if not selected_path.exists():
            export_artifact(repository, result.selected_version.version_id, selected_path)

        def complete_execution_id(label):
            evidence = collector.evidence.get(label)
            if evidence is None or evidence.status != "complete":
                return None
            try:
                return collector.execution_id_for(label)
            except ValueError:
                return None

        selected_matches = [
            (label, evidence)
            for label, evidence in collector.evidence.items()
            if evidence.artifact_digest == result.selected_version.artifact_digest
        ]
        selected_complete = [
            (label, evidence)
            for label, evidence in selected_matches
            if evidence.status == "complete"
        ]
        selected_execution = None
        if len(selected_complete) == 1:
            selected_execution = complete_execution_id(selected_complete[0][0])
        selected_execution_status = (
            "complete"
            if selected_execution is not None
            else "ambiguous"
            if len(selected_complete) > 1
            else "missing"
            if not selected_matches
            else "failed"
        )
        execution_statuses = {
            label: evidence.status for label, evidence in collector.evidence.items()
        }
        summary = {
            "run_id": run_id,
            "algorithm": config["method"],
            "evaluation_mode": "public",
            "promotion": "disabled",
            "public_seed_count": public_seed_count,
            "best_public_version": result.selected_version.version_id
            if selected_execution
            else None,
            "selected_version": result.selected_version.version_id,
            "selected_execution": selected_execution,
            "execution_statuses": execution_statuses,
            "selected_execution_status": selected_execution_status,
            "baseline_version": baseline.version_id,
            "reason": result.reason,
            "trial_count": result.trial_count,
            "artifacts": {
                "selected": str(selected_path),
                "history": str(output / "history"),
                "search": str(private / "search"),
                "public_envelope": str(envelope_path),
            },
        }
        if math_evolution:
            from alphahebe.integrations.diana.optimization.math_evolution import math_report

            summary["math_evolution"] = math_report(executor, collector.evidence, output)
            summary["math_evolution"]["solution_start"] = config.get("solution_start", "original")
            summary["math_evolution"]["solve_limit"] = (options.get("iterations", 1) + 1) * config[
                "solution_rounds"
            ]
            if summary["math_evolution"]["selected_answer_sha256"] is None:
                summary["best_public_version"] = None
                summary["selected_execution_status"] = "unscored"
        if revision_search:
            from alphahebe.integrations.diana.benchmarks.ale_bench import revision_report

            search = result.proposal.search_record if result.proposal else {}
            summary["public_seeds"] = list(range(public_seed_count))
            summary["attempts"] = revision_report(
                search.get("observations", ()), collector.evidence, private, search.get("best")
            )
            summary["artifacts"]["private_aggregates"] = str(private / "private-aggregates.json")
        write_json(output / "summary.json", summary)
        return summary


def _run_locked(config, output, envelopes, budget, resume, reflection, proposer, diagnosis):
    candidate_check = None
    prompt_mutation = None
    source_objective = None
    private = output / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    access_path = private / "history-access"
    if not resume:
        with access_path.open("x") as stream:
            access_path.chmod(0o600)
            stream.write(secrets.token_hex(32))
    access_token = access_path.read_text()
    repository = RunRepository(output / "history", protected_access_token=access_token)
    run_id = config.get("run_id") or config["method"]
    if resume:
        # A rejected resume must leave no repository rows or journal writes
        # behind: validate the target run and the persisted call identity
        # before any further construction.
        from alphahebe.runs import UnknownRecordError

        try:
            saved_run = repository.get_run(run_id)
        except UnknownRecordError as exc:
            raise ValueError(
                f"Resume target run {run_id!r} not found; rerun into a fresh output"
            ) from exc
        for authority in ("search", "promotion"):
            journal_path = private / f"{authority}-calls.json"
            if journal_path.exists():
                persisted = json.loads(journal_path.read_text())["state"]["identity"]
                if persisted.get("config_digest") != digest(config):
                    raise ValueError(f"{authority.capitalize()} resume identity changed")
    artifact = config["artifact"]
    options = config["optimizer"]
    executors = []
    if config["method"] in {"gepa", "aflow", "textgrad", "skillopt"}:
        if set(artifact) != {"kind", "agent"} or artifact["kind"] != "configuration":
            raise ValueError("Configuration search requires a configuration artifact")
        agent = artifact["agent"]
        skill_scope = config["method"] == "skillopt" and agent["name"] == "hebe_skill_harness"
        prompt_slot_scope = (
            agent["name"] == "hebe_prompt_harness"
            and agent["config"].get("edit_route") == "candidate_ts"
        )
        pi_workflow = PI_WORKFLOW_KEY in agent["config"]
        policy = (
            _aflow_policy(options.get("mutable_paths"), pi_workflow=pi_workflow)
            if config["method"] == "aflow"
            else StructuredMutationPolicy(
                frozenset(
                    {
                        ConfigSelector(
                            ("config", "skill", "instructions")
                            if skill_scope
                            else ("config", "prompt")
                            if prompt_slot_scope
                            else ("config", "system_prompt")
                        )
                    }
                )
            )
        )
        adapter_type = PiWorkflowArtifactAdapter if pi_workflow else ConfigurationArtifactAdapter
        adapter = adapter_type(repository, run_id, policy=policy, method_id=config["method"])
        for authority, envelope in zip(("search", "promotion"), envelopes, strict=True):
            executor_type = PiWorkflowDianaExecutor if pi_workflow else DianaExecutor
            math_options = {}
            if "solution_start" in config and "solution_rounds" not in config:
                from alphahebe.integrations.diana.optimization.ale_evolution import (
                    ALEConfigurationEvolutionExecutor,
                    ALEWorkflowEvolutionExecutor,
                )

                executor_type = (
                    ALEWorkflowEvolutionExecutor
                    if pi_workflow
                    else ALEConfigurationEvolutionExecutor
                )
                math_options = {
                    "solution_start": config["solution_start"],
                    "inherit_solution": authority == "search",
                }
            if "solution_rounds" in config:
                from alphahebe.integrations.diana.optimization.math_evolution import (
                    MathConfigurationEvolutionExecutor,
                    MathWorkflowEvolutionExecutor,
                )

                executor_type = (
                    MathWorkflowEvolutionExecutor
                    if pi_workflow
                    else MathConfigurationEvolutionExecutor
                )
                math_options = {
                    "rounds": config["solution_rounds"],
                    "solution_start": config.get("solution_start", "original")
                    if authority == "search"
                    else "original",
                }
            executor = executor_type(
                private / authority,
                envelope,
                **({"agent": agent} if pi_workflow else {}),
                **math_options,
            )
            executors.append(executor)
        if reflection is None:
            from alphahebe.integrations.providers.openai import OpenAIMessageLLM

            settings = dict(options["reflection"])
            reflection_kind = settings.pop("kind", None)
            if reflection_kind in {"codex", "codex_remote"}:
                from alphahebe.integrations.providers.codex_reflection import CodexReflectionLLM

                reflection = CodexReflectionLLM(
                    workspace=private / "reflection", kind=reflection_kind, **settings
                )
            else:
                reflection = OpenAIMessageLLM(**settings)
        proposer_identity = reflection.run_identity
        if config["method"] == "gepa":
            from alphahebe.integrations.providers.gepa_provenance import backend_identity

            proposer_identity = {"reflection": proposer_identity, "backend": backend_identity()}
        elif config["method"] == "aflow":
            from alphahebe.optimization.methods.text.aflow.upstream import aflow_source_digest

            source_digest = aflow_source_digest(options["root"])
            aflow_identity = {"source_digest": source_digest, "replay_schema": 1}
            if options.get("execution_mode") == "steps":
                from alphahebe.optimization.methods.text.aflow.steps import component_identity

                aflow_identity["component_identity"] = component_identity()
            if resume and saved_run.manifest.get("aflow") != aflow_identity:
                raise ValueError("AFlow source or replay identity changed")
    else:
        from alphahebe.integrations.diana._internal.harness_hooks import harness_proposal_objective
        from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor
        from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter

        if set(artifact) - {"edit_scope"} != {
            "kind",
            "workspace",
            "revision",
            "entrypoint",
            "agent",
        }:
            raise ValueError("Source artifact requires workspace, revision, entrypoint and agent")
        if artifact["kind"] != "source":
            raise ValueError("Meta-Harness CLI requires a source artifact")

        policy = SourceMutationPolicy(
            frozenset({SourceSelector(artifact["entrypoint"], "replace_file")})
        )
        from alphahebe.integrations.diana.harnesses.harness_bundle import (
            HarnessBundleArtifactAdapter,
        )

        full_harness = artifact.get("edit_scope") == "full_harness"
        if artifact.get("edit_scope", "entrypoint") not in {"entrypoint", "full_harness"}:
            raise ValueError("Unknown Meta-Harness edit scope")
        if artifact["entrypoint"].endswith(".json") != full_harness:
            raise ValueError("JSON harness bundles require explicit full_harness edit scope")
        adapter_type = HarnessBundleArtifactAdapter if full_harness else SourceArtifactAdapter
        adapter = adapter_type(
            repository,
            run_id,
            revision=artifact["revision"],
            policy=policy,
            method_id=config["method"],
        )
        for authority, envelope in zip(("search", "promotion"), envelopes, strict=True):
            executor_type = HarnessSourceDianaExecutor
            math_options = {}
            if "solution_start" in config and "solution_rounds" not in config:
                from alphahebe.integrations.diana.optimization.ale_evolution import (
                    ALESourceEvolutionExecutor,
                )

                executor_type = ALESourceEvolutionExecutor
                math_options = {
                    "solution_start": config["solution_start"],
                    "inherit_solution": authority == "search",
                }
            if "solution_rounds" in config:
                from alphahebe.integrations.diana.optimization.math_evolution import (
                    MathEvolutionExecutor,
                )

                executor_type = MathEvolutionExecutor
                math_options = {
                    "rounds": config["solution_rounds"],
                    "solution_start": config.get("solution_start", "original")
                    if authority == "search"
                    else "original",
                }
            executors.append(
                executor_type(
                    private / authority,
                    envelope,
                    materializer=adapter.materializer,
                    agent=artifact["agent"],
                    entrypoint=artifact["entrypoint"],
                    **math_options,
                )
            )
        target = artifact["agent"]
        prompt_mutation = executors[0].prompt_mutation
        objective = options["objective"]
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be nonempty")
        if prompt_mutation:
            slot = prompt_mutation.describe_mutations()["selector"]
            source_objective = (
                f"{objective}\n\nOnly replace {slot} with plain solver system-prompt "
                "guidance. Do not write code: an owned harness hook loads the text."
            )
        else:
            source_objective = harness_proposal_objective(
                objective,
                target["name"],
                edit_scope="full_harness" if full_harness else "entrypoint",
            )
        search = envelopes[0].configuration
        if prompt_mutation or (
            target["name"] == "pi"
            and target["config"].get("runtime", "podman") in {"podman", "process"}
            and search["benchmark_name"] == search["scorer_name"] == "ale_bench"
            and search.get("scorer_config", {}).get("evaluation_mode") == "public"
        ):
            candidate_check = executors[0].candidate_effect
        if proposer is None:
            from alphahebe.integrations.pi.proposer import PiCodeProposer
            from alphahebe.integrations.providers.codex import CodexProposer
            from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer

            settings = dict(options["proposer"])
            provider = settings.pop("kind", "codex")
            from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer

            providers = {
                "codex": CodexProposer,
                "codex_remote": RemoteCodexProposer,
                "structured_chat": StructuredChatCodeProposer,
                "pi": PiCodeProposer,
            }
            if not isinstance(provider, str) or provider not in providers:
                raise ValueError("Proposer kind must be codex, codex_remote, structured_chat or pi")
            if (
                provider == "pi"
                and prompt_mutation is None
                and target["name"]
                in {
                    "pi",
                    "opencode",
                }
            ):
                settings["api_reference"] = "pi_harness" if full_harness else target["name"]
            proposer = providers[provider](workspace=private / "proposer", **settings)
        proposer_identity = proposer.identity
    identity = {
        "config_digest": digest(config),
        "method": config["method"],
        "search": executors[0].identity,
        "promotion": executors[1].identity,
        "proposer": proposer_identity,
        "search_feedback_projection_version": FEEDBACK_PROJECTION_VERSION,
    }
    if diagnosis is not None:
        identity["diagnosis"] = diagnosis[2]
    if candidate_check is not None:
        identity["candidate_effect_preflight"] = (
            "packaged-system-prompt-mock-v2" if prompt_mutation else "pi-public-ale-mock-v2"
        )
    if source_objective is not None and source_objective != options["objective"]:
        identity["source_objective_digest"] = digest(source_objective)
    if config["method"] == "aflow":
        identity["aflow"] = aflow_identity
    # Run creation is idempotent only for an exactly matching immutable manifest.
    repository.create_run(run_id, identity)
    run_budget = None
    measurement_counts = (1, 1)
    if "run_budget" in config:
        limits, measurement_counts = validate_run_budget(config, envelopes)
        run_budget = RunBudgetLedger(private / "run-budget.json", limits, identity, resume=resume)
        from alphahebe.optimization.lifecycle.metering import BudgetedProposer, BudgetedReflection

        if reflection is not None:
            reflection = BudgetedReflection(reflection, run_budget)
        if proposer is not None:
            proposer = BudgetedProposer(proposer, run_budget)
    if resume:
        baseline_id = json.loads((private / "baseline.json").read_text())["version"]
        baseline = repository.get_version(baseline_id)
    else:
        if config["method"] == "meta_harness":
            source = adapter.materializer.load(artifact["workspace"])
            if not full_harness and set(source.files) != {artifact["entrypoint"]}:
                raise ValueError("Meta-Harness requires a single-file workspace")
            if prompt_mutation:
                prompt_mutation.read_prompt(source)
        baseline = adapter.seed(
            artifact["agent"]
            if config["method"] in {"gepa", "aflow", "textgrad", "skillopt"}
            else artifact["workspace"]
        )
        write_json(private / "baseline.json", {"version": baseline.version_id})
    journals, collectors = [], []
    for authority, executor, envelope, measurement_count in zip(
        ("search", "promotion"), executors, envelopes, measurement_counts, strict=True
    ):
        path = private / f"{authority}.json"
        if path.exists() and json.loads(path.read_text()) != json.loads(
            json.dumps(asdict(envelope))
        ):
            raise ValueError("Persisted evaluation envelope changed")
        write_json(path, asdict(envelope))
        journal = SearchJournal(private / f"{authority}-calls.json", identity, resume=resume)
        journals.append(journal)
        collectors.append(
            JournalEvidenceCollector(
                RepositoryEvidenceCollector(
                    DianaEvidenceCollector(repository, executor),
                    repository,
                    run_id=run_id,
                    authority=authority,
                    envelope=executor.identity,
                ),
                journal,
                repository,
                run_id,
                authority,
                access_token=access_token if authority == "promotion" else None,
                run_budget=run_budget,
                measurement_count=measurement_count,
                attempts_per_sample=(envelope.configuration.get("task_retries", 0) + 1)
                * config.get("solution_rounds", 1),
            )
        )
    method_journal = SearchJournal(private / "method-calls.json", identity, resume=resume)
    if config["method"] == "aflow" and any(
        call["status"] != "complete" for call in method_journal.state["calls"]
    ):
        raise RuntimeError("AFlow dispatch is unresolved; refusing to repeat it")
    if config["method"] == "aflow" and resume:
        for journal, collector in zip(journals, collectors, strict=True):
            for index, call in enumerate(journal.state["calls"]):
                if call["status"] != "complete":
                    request = call["request"]
                    version = repository.get_version(request["version"])
                    if (
                        collector.reconcile(
                            version, request["candidate_id"], consume=False, offset=index
                        )
                        is None
                    ):
                        raise RuntimeError("AFlow evaluation dispatch is unresolved")
    if "solution_rounds" in config:
        from alphahebe.integrations.diana.optimization.math_evolution import MathEvolutionFeedback

        feedback = MathEvolutionFeedback(collectors[0], executors[0])
    else:
        feedback = TrainingFeedback(collectors[0], executors[0])
    search_config = envelopes[0].configuration
    if (
        config["method"] == "meta_harness"
        and artifact["agent"]["name"] == "pi"
        and search_config["benchmark_name"] == search_config["scorer_name"] == "ale_bench"
        and search_config.get("scorer_config", {}).get("evaluation_mode") == "public"
    ):
        from alphahebe.integrations.diana.benchmarks.ale_bench import PiALEMetaHarnessFeedback

        feedback = PiALEMetaHarnessFeedback(collectors[0], executors[0])
    elif (
        config["method"] == "gepa"
        and search_config["benchmark_name"] == search_config["scorer_name"] == "ale_bench"
        and search_config.get("scorer_config", {}).get("evaluation_mode") == "public"
    ):
        from alphahebe.integrations.diana.benchmarks.ale_bench import PublicALEPromptFeedback

        feedback = PublicALEPromptFeedback(collectors[0], executors[0])
    score_only = options.get("feedback") == "score_only"
    if diagnosis is not None:
        from alphahebe.integrations.diana.optimization.diagnosis import DiagnosisFeedback

        diagnosis_journal = SearchJournal(private / "diagnosis-calls.json", identity, resume=resume)
        journals.append(diagnosis_journal)
        feedback = DiagnosisFeedback(
            (lambda _: {}) if score_only else feedback,
            private / "diagnosis",
            diagnosis_journal,
            diagnosis[0],
            diagnosis[1],
            trace_provider=feedback.diagnostic_traces,
            run_budget=run_budget,
        )
    elif score_only:
        feedback = None
    if config["method"] == "gepa":
        from alphahebe.optimization.methods.text.gepa.workflow import GEPAWorkflowOptimizer

        def replace_prompt(parent, prompt):
            child = copy.deepcopy(parent)
            child["config"]["prompt" if prompt_slot_scope else "system_prompt"] = prompt
            adapter.validate_candidate(parent, child, policy)
            return child

        method = GEPAWorkflowOptimizer(
            read_prompt=lambda candidate: candidate["config"][
                "prompt" if prompt_slot_scope else "system_prompt"
            ],
            replace_prompt=replace_prompt,
            candidate_digest=adapter.candidate_digest,
            reflection_llm=reflection,
            steps=options.get("steps", 1),
            compute_budget=ComputeBudget.from_config(options.get("budget")),
            optimizer_config=options.get("engine"),
            journal=method_journal,
            run_identity=identity,
            feedback=feedback,
        )
    elif config["method"] in {"textgrad", "skillopt"}:
        from alphahebe.integrations.diana.optimization.prompt_workflow import DianaPromptOptimizer

        def replace_native_prompt(parent, prompt):
            child = copy.deepcopy(parent)
            if skill_scope:
                child["config"]["skill"]["instructions"] = prompt
            else:
                child["config"]["prompt" if prompt_slot_scope else "system_prompt"] = prompt
            adapter.validate_candidate(parent, child, policy)
            return child

        method = DianaPromptOptimizer(
            method=config["method"],
            read_prompt=lambda candidate: (
                candidate["config"]["skill"]["instructions"]
                if skill_scope
                else candidate["config"]["prompt" if prompt_slot_scope else "system_prompt"]
            ),
            replace_prompt=replace_native_prompt,
            candidate_digest=adapter.candidate_digest,
            reflection=reflection,
            feedback=feedback,
            steps=options.get("steps", 1),
            batch_size=options.get("batch_size", 1),
            compute_budget=ComputeBudget.from_config(options.get("budget")),
            options=options.get("engine"),
            journal=method_journal,
            run_identity=identity,
        )
    elif config["method"] == "aflow":
        from tempfile import mkdtemp

        from alphahebe.optimization.methods.text.aflow.optimizer import AFlowWorkflowOptimizer

        workspace = private / "aflow"
        if resume:
            # Upstream files are derived from the ordered journals. Preserve each
            # previous attempt and reconstruct into an empty owned directory.
            workspace.mkdir(exist_ok=True, mode=0o700)
            workspace = Path(mkdtemp(prefix="replay-", dir=workspace))
        method = AFlowWorkflowOptimizer(
            artifact_adapter=adapter,
            aflow_root=options["root"],
            optimizer_llm=reflection,
            workspace=workspace,
            journal=method_journal,
            source_digest=source_digest,
            **{
                key: value
                for key, value in options.items()
                if key not in {"root", "reflection", "mutable_paths"}
            },
        )
    else:
        from alphahebe.integrations.bindings.source_search import SourceFileAdapter
        from alphahebe.integrations.diana.harnesses.harness_bundle import HarnessBundleFileAdapter
        from alphahebe.optimization.methods.text.meta_harness import MetaHarnessOptimizer

        method = MetaHarnessOptimizer(
            artifact_adapter=(
                HarnessBundleFileAdapter(adapter)
                if full_harness
                else prompt_mutation or SourceFileAdapter(adapter.materializer)
            ),
            proposer=proposer,
            objective=source_objective,
            iterations=options.get("iterations", 1),
            journal=method_journal,
            feedback=feedback,
            candidate_check=candidate_check,
        )
    result = WorkflowOptimizationController(
        method,
        adapter,
        budget=budget,
        mutation_policy=policy,
        search_collector=collectors[0],
        promotion_collector=collectors[1],
        repository=repository,
        run_id=run_id,
    ).run(baseline)
    if result.reason != "no_change" and result.candidate_version is None:
        raise RuntimeError(f"Optimization failed: {result.reason}; inspect recorded rejection")
    if result.reason == "no_change":
        # An unchanged winner still needs a held-out baseline measurement and a
        # valid export/replay target. Do not rerun it as a fictitious new candidate.
        heldout = collectors[1].collect(baseline, "incumbent")
        if heldout.status != "complete":
            raise RuntimeError("Promotion execution failed; inspect private evidence")
        execution_id = collectors[1].execution_id_for("incumbent")
        candidate_execution_id = execution_id
    else:
        if result.incumbent.status != "complete" or result.candidate.status != "complete":
            raise RuntimeError("Promotion execution failed; inspect private evidence")
        execution_id = collectors[1].execution_id_for(
            "candidate" if result.promoted else "incumbent"
        )
        candidate_execution_id = collectors[1].execution_id_for("candidate")
    repository.record_promotion(
        run_id=run_id,
        incumbent_execution_id=collectors[1].execution_id_for("incumbent"),
        candidate_execution_id=candidate_execution_id,
        selected_version_id=result.selected_version.version_id,
        outcome="promoted" if result.promoted else "retained",
        reason=result.reason,
        idempotency_key="final-promotion",
    )
    for journal in journals:
        journal.finish()
    if config["method"] == "aflow":
        method_journal.finish()
    snapshot = {
        "method": config["method"],
        "run_id": run_id,
        "search_record": dict(result.proposal.search_record) if result.proposal else {},
        "mutation_record": dict(result.proposal.mutation_record) if result.proposal else {},
        "call_journals": {
            journal.path.name: digest(journal.state) for journal in [*journals, method_journal]
        },
    }
    write_json(private / "search-result.json", snapshot)
    repository.link_method_checkpoint(
        run_id=run_id,
        method_id=config["method"],
        checkpoint_ref="private/search-result.json",
        checkpoint_digest=digest(snapshot),
        repository_high_water_mark=repository.high_water_mark(run_id),
    )
    selected_path = output / "selected"
    if not selected_path.exists():
        export_artifact(repository, result.selected_version.version_id, selected_path)
    else:
        manifest = json.loads((selected_path / "manifest.json").read_text())
        if (
            hashlib.sha256((selected_path / "payload.bin").read_bytes()).hexdigest()
            != result.selected_version.artifact_digest
            or manifest["version"]["version_id"] != result.selected_version.version_id
        ):
            raise ValueError("Existing export differs from the selected artifact")
    summary = {
        "run_id": run_id,
        "selected_version": result.selected_version.version_id,
        "selected_execution": execution_id,
        "baseline_version": baseline.version_id,
        "promoted": result.promoted,
        "reason": result.reason,
        "trial_count": result.trial_count,
    }
    if "solution_rounds" in config:
        from alphahebe.integrations.diana.optimization.math_evolution import math_report

        summary["math_evolution"] = math_report(executors[0], collectors[0].evidence, output)
        summary["math_evolution"]["solution_start"] = config.get("solution_start", "original")
    if run_budget is not None:
        summary["run_budget"] = run_budget.snapshot()
    write_json(output / "summary.json", summary)
    return summary


def _aflow_policy(paths, *, pi_workflow=False):
    """Authorize target configuration fields, never model or evaluator authority."""
    if pi_workflow and paths != [["config", PI_WORKFLOW_KEY]]:
        raise ValueError("AFlow Pi workflow search must select config.pi_workflow alone")
    allowed = {PI_WORKFLOW_KEY} if pi_workflow else {"system_prompt", "max_tokens", "reasoning"}
    if not isinstance(paths, list) or not paths:
        raise ValueError("AFlow mutable_paths must be a non-empty list of path lists")
    selectors = []
    for path in paths:
        if (
            not isinstance(path, list)
            or len(path) != 2
            or path[0] != "config"
            or path[1] not in allowed
        ):
            raise ValueError("AFlow mutable_paths must select supported Diana harness fields")
        selectors.append(ConfigSelector(tuple(path)))
    if len(set(selectors)) != len(selectors):
        raise ValueError("AFlow mutable_paths must be unique")
    return StructuredMutationPolicy(frozenset(selectors))


def _require_endpoint(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} is blank; bind the model endpoint before execution")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{field} must be an HTTP(S) endpoint without credentials or query")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"{field} has an invalid port") from exc


def _validate_model_bindings(config, *, reflection):
    agent_config = config.get("artifact", {}).get("agent", {}).get("config", {})
    if "api_base" in agent_config:
        _require_endpoint(agent_config["api_base"], "artifact.agent.config.api_base")
    if config["method"] == "meta_harness":
        settings = config["optimizer"].get("proposer", {})
        if settings.get("kind") == "pi":
            _require_endpoint(
                settings.get("runtime", {}).get("base_url"), "optimizer.proposer.runtime.base_url"
            )
        elif settings.get("kind") == "structured_chat":
            _require_endpoint(settings.get("base_url"), "optimizer.proposer.base_url")
    if config["method"] not in {"gepa", "aflow"}:
        return
    options = config["optimizer"]
    settings = options.get("reflection", {})
    if reflection is None and settings.get("kind") not in {"codex", "codex_remote"}:
        _require_endpoint(settings.get("base_url"), "optimizer.reflection.base_url")
    if config["method"] != "gepa":
        return
    strategy = options.get("engine", {}).get("reflection_strategy", "standard")
    json_transport = settings.get("response_format") == "json_object"
    if json_transport != (strategy == "json_prompt"):
        raise ValueError(
            "GEPA json_prompt strategy and json_object transport must be configured together"
        )


def bind_model_endpoints(
    config, *, solver_api_base=None, reflection_base_url=None, proposer_base_url=None
):
    """Bind blank template endpoints without silently overriding a frozen value."""
    bound = copy.deepcopy(config)
    if solver_api_base is not None:
        target = bound["artifact"]["agent"]["config"]
        if target.get("api_base") not in (None, ""):
            raise ValueError("--solver-api-base conflicts with artifact.agent.config.api_base")
        _require_endpoint(solver_api_base, "--solver-api-base")
        target["api_base"] = solver_api_base
    if reflection_base_url is not None:
        if bound["method"] not in {"gepa", "aflow"}:
            raise ValueError("--reflection-base-url is supported only for GEPA and AFlow")
        target = bound["optimizer"]["reflection"]
        if target.get("base_url") not in (None, ""):
            raise ValueError("--reflection-base-url conflicts with optimizer.reflection.base_url")
        _require_endpoint(reflection_base_url, "--reflection-base-url")
        target["base_url"] = reflection_base_url
    if proposer_base_url is not None:
        target = bound["optimizer"].get("proposer", {})
        if bound["method"] != "meta_harness" or target.get("kind") not in {"structured_chat", "pi"}:
            raise ValueError("--proposer-base-url requires Meta-Harness structured_chat or pi")
        if target.get("kind") == "pi":
            target = target["runtime"]
        if target.get("base_url") not in (None, ""):
            raise ValueError("--proposer-base-url conflicts with optimizer.proposer.base_url")
        _require_endpoint(proposer_base_url, "--proposer-base-url")
        target["base_url"] = proposer_base_url
    return bound


def run_file(
    config_path: Path,
    output: Path,
    *,
    resume=False,
    solver_api_base=None,
    reflection_base_url=None,
    proposer_base_url=None,
):
    """Resolve recipe-relative resources and execute the existing optimization."""
    config = bind_model_endpoints(
        load_optimizer_config(config_path),
        solver_api_base=solver_api_base,
        reflection_base_url=reflection_base_url,
        proposer_base_url=proposer_base_url,
    )
    if "workspace" in config.get("artifact", {}):
        config["artifact"]["workspace"] = str(
            (config_path.resolve().parent / config["artifact"]["workspace"]).resolve()
        )
    diagnosis = config.get("optimizer", {}).get("diagnosis", {})
    if diagnosis.get("taxonomy_path"):
        diagnosis["taxonomy_path"] = str(
            (config_path.resolve().parent / diagnosis["taxonomy_path"]).resolve()
        )
    if config.get("method") == "aflow" and "root" in config.get("optimizer", {}):
        config["optimizer"]["root"] = str(
            (config_path.resolve().parent / config["optimizer"]["root"]).resolve()
        )
    return run(config, output, resume=resume)

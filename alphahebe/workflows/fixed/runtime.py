"""One explicit recipe owns the optimizer, task, effects and final acceptance."""

from __future__ import annotations

import fcntl
import json
import secrets
from dataclasses import asdict, is_dataclass
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.pi import PiOptimizerSession
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig, ChatOptimizerSession
from alphahebe.runs import RunRepository
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.workflows.fixed.config import PipelineConfig, load_pipeline_config
from alphahebe.workflows.fixed.task import (
    ModelTask,
    WorkflowTask,
    call_factory,
    check_target_identity,
    factory_identity,
    require_keys,
)


def compose_task(config, context):
    """Load only the declared trusted adapter, after the run owner takes its lock."""
    if config.candidate["kind"] == "model":
        from alphahebe.workflows.fixed.tasks.model import validate_model_config

        validate_model_config(config)
    name = config.task["adapter"]
    if name == "classification":
        from alphahebe.workflows.fixed.tasks.classification import create_classification_task

        task = create_classification_task(config, context)
    elif name == "workflow":
        from alphahebe.workflows.fixed.tasks.workflow import create_workflow_task

        task = create_workflow_task(config, context)
    elif name == "diana":
        from alphahebe.workflows.fixed.tasks.diana import create_diana_task

        task = create_diana_task(config, context)
    elif name == "pi-native-program":
        from alphahebe.workflows.fixed.tasks.pi_native_program import create_pi_native_program_task

        task = create_pi_native_program_task(config, context)
    elif name == "evox-native":
        raise ValueError(
            "Task adapter evox-native was renamed to pi-native-program; "
            "use a new run ID/output, or the original frozen source to resume an old run"
        )
    elif name == "model":
        from alphahebe.workflows.fixed.tasks.model import create_model_task

        task = create_model_task(config, context)
    elif name == "factory":
        require_keys(config.task["options"], {"factory"}, "factory task")
        spec = config.task["options"]["factory"]
        task = call_factory(spec, context)
        if not isinstance(task, WorkflowTask | ModelTask):
            raise TypeError("Task factory must return a WorkflowTask or ModelTask")
        check_target_identity(config.models.get("target"), task.identity.get("target_model"))
        task.identity["factory"] = factory_identity(spec, base_dir=config.base_dir)
    else:
        raise ValueError(f"Unknown task adapter: {name}; use an explicit factory binding")
    if isinstance(task, ModelTask) != (config.candidate["kind"] == "model"):
        raise ValueError("Task adapter does not support the configured candidate kind")
    if isinstance(task, WorkflowTask):
        if task.candidate_kind != config.candidate["kind"]:
            raise ValueError("Task adapter does not support the configured candidate kind")
        ids = task.task_ids
        selection = task.selection_ids or ids
        if (
            not ids
            or len(set(ids)) != len(ids)
            or any(not isinstance(x, str) or not x for x in ids)
        ):
            raise ValueError("Task must declare unique authorized search IDs")
        if (
            not selection
            or len(set(selection)) != len(selection)
            or any(not isinstance(x, str) or not x for x in selection)
        ):
            raise ValueError("Task must declare unique selection IDs")
        if config.acceptance["promotion"] == "independent" and not callable(task.promotion):
            raise ValueError("Task adapter does not support independent promotion")
        if config.acceptance["promotion"] == "disabled" and task.promotion is not None:
            raise ValueError("Task adapter configured promotion despite disabled acceptance")
        if task.resolve_selected is not None and not callable(task.resolve_selected):
            raise TypeError("Task selected-artifact resolver must be callable")
    digest(task.identity)
    return task


def _workflow_optimizer(config, task, session, journal):
    from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig
    from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig
    from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
    from alphahebe.optimization.lifecycle.strategies import parse_features
    from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer

    search = config.search
    batch = search["batches"]
    scoring = dict(search["scoring"])
    for key in ("quality_bounds", "extra_quality_bounds"):
        if scoring.get(key) is not None:
            scoring[key] = tuple(scoring[key])
    return AgentWorkflowOptimizer(
        features=parse_features(config.strategies),
        session=session,
        artifact_adapter=task.artifact_adapter,
        objective=config.task["objective"],
        feedback=task.feedback,
        feedback_identity=task.feedback_identity,
        journal=journal,
        seed=config.run["seed"],
        max_tool_calls=search["max_tool_calls"],
        trial_timeout_s=config.execution["timeout_seconds"],
        batch_config=BatchSearchConfig(
            train_ids=tuple(task.task_ids),
            selection_ids=tuple(task.selection_ids or task.task_ids),
            reflection_minibatch_size=batch["reflection_size"],
            max_iterations=search["iterations"],
        ),
        search_config=RevisionSearchConfig(**search["revision"]),
        scoring_config=ScoringConfig(**scoring),
        component_map=task.component_map,
        edit_policy=task.edit_policy,
        read_only_context=task.read_only_context,
        termination_mode="controller",
        controller_session_rollover=search["controller_session_rollover"],
        session_retry_limit=search["session_retry_limit"],
        skill_bindings=config.data.get("skill_bindings"),
        artifact_kind=config.candidate["kind"],
    )


def _json_result(value):
    return asdict(value) if is_dataclass(value) else value


def _run_workflow(config, task, session, context):
    from alphahebe.optimization.lifecycle.contracts.trials import TrialBudget

    identity = {
        "configuration": config.identity,
        "task": task.identity,
        "optimizer": dict(session.identity),
    }
    path = context["output"] / "private" / "search.json"
    journal = SearchJournal(
        path,
        identity,
        resume=context["resume"] and (not context["initializing"] or path.exists()),
    )
    optimizer = _workflow_optimizer(config, task, session, journal)
    write_json(context["phase_path"], {"stage": "searching"})
    proposal = optimizer.optimize(
        task.incumbent, budget=TrialBudget(config.search["max_trials"]), run_trial=task.run_trial
    )
    if "terminal" not in journal.state:
        journal.complete({"selected": proposal.search_record["selected"]})
    selected = proposal.search_record["selected"]
    summary = {
        "schema": "alphahebe.pipeline-result.v1",
        "run_id": config.run["id"],
        "candidate_kind": config.candidate["kind"],
        "selected": selected,
        "search_selected": selected,
        "artifact_digest": task.artifact_adapter.candidate_digest(proposal.candidate_config),
        "search_artifact_digest": task.artifact_adapter.candidate_digest(proposal.candidate_config),
        "search_score": proposal.search_record["candidates"][selected]["score"],
        "trials_used": task.run_trial.trials_used,
        "acceptance": {"status": "disabled"},
    }
    write_json(context["output"] / "private" / "search-result.json", proposal.search_record)
    if task.promotion is not None:
        acceptance = SearchJournal(
            context["output"] / "private" / "acceptance.json",
            identity,
            resume=(context["output"] / "private" / "acceptance.json").exists()
            and context["resume"],
        )
        decision = acceptance.call(
            {"artifact_digest": summary["artifact_digest"], "phase": "independent-promotion"},
            lambda: _json_result(task.promotion(proposal)),
        )
        acceptance.finish()
        summary["acceptance"] = decision
    selected_candidate = proposal.candidate_config
    if task.resolve_selected is not None:
        selected_candidate = task.resolve_selected(proposal, summary["acceptance"])
        summary["artifact_digest"] = task.artifact_adapter.candidate_digest(selected_candidate)
        if summary["acceptance"].get("selected") == "incumbent":
            summary["selected"] = "baseline"
        if "selected_version" in summary["acceptance"]:
            summary["selected_version"] = summary["acceptance"]["selected_version"]
        summary["completion_status"] = summary["acceptance"].get("completion_status", "completed")
    write_json(context["output"] / "selected.json", task.artifact_adapter.files(selected_candidate))
    write_json(context["output"] / "result.json", summary)
    return summary


def _run_model(config, task, session, context):
    from alphahebe.optimization.methods.agent.model import AgentModelOptimizer

    optimizer = AgentModelOptimizer(
        session=session,
        objective=config.task["objective"],
        max_tool_calls=config.search["max_tool_calls"],
        run_identity={
            "configuration_digest": digest(config.identity),
            "task_digest": digest(task.identity),
        },
    )
    write_json(context["phase_path"], {"stage": "searching"})
    result = task.controller.optimize(
        config.run["id"],
        task.checkpoint,
        optimizer=optimizer,
        recipes=task.recipes,
        search=task.search,
        feedback=task.feedback,
        feedback_identity=task.feedback_identity,
        budget=task.budget,
        max_repair_attempts=config.search["revision"]["max_revisions"],
    )
    summary = {
        "schema": "alphahebe.pipeline-result.v1",
        "run_id": result.run_id,
        "candidate_kind": "model",
        "selected": result.selected_version.version_id,
        "artifact_digest": result.selected_version.artifact_digest,
        "training_execution_ids": list(result.training_execution_ids),
        "acceptance": asdict(result.decision),
    }
    write_json(context["output"] / "result.json", summary)
    return summary


def _completed_search(path):
    raw = json.loads(path.read_text())
    state = raw["state"]
    if digest(state) != raw["digest"]:
        raise ValueError("Search journal digest mismatch")
    return isinstance(state.get("terminal"), dict) and all(
        call["status"] == "complete" for call in state["calls"]
    )


def _require_unspent_initialization(repository, run_id, private):
    receipt_dirs = (private / "executions" / "receipts", private.parent / "trial-receipts")
    if repository.list_executions(run_id) or any(
        any(directory.rglob("*.json")) for directory in receipt_dirs
    ):
        raise RuntimeError("Pipeline initialization contains spent or unresolved effects")
    for path in private.glob("*.json"):
        raw = json.loads(path.read_text())
        state = raw.get("state")
        if isinstance(state, dict) and state.get("calls"):
            raise RuntimeError("Pipeline initialization contains spent or unresolved effects")


def _implementation_digest():
    root = Path(__file__).resolve().parents[2]
    records = {
        path.relative_to(root).as_posix(): path.read_text()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in {".py", ".json"} and "node_modules" not in path.parts
    }
    return digest(records)


def run_pipeline(config: PipelineConfig | str | Path, *, session=None):
    """Run/recover one recipe; injecting a scripted session is a test seam."""
    if not isinstance(config, PipelineConfig):
        config = load_pipeline_config(config)
    output, resume = Path(config.run["output"]), config.run["resume"]
    package_root = Path(__file__).resolve().parents[2]
    if output.resolve().is_relative_to(package_root):
        raise ValueError("Pipeline output must be outside the framework package")
    if config.candidate["kind"] == "model" and resume:
        raise ValueError("Model training has no automatic resume; reconcile its durable job first")
    if resume and not output.is_dir():
        raise FileNotFoundError("Pipeline resume directory is missing")
    output.mkdir(parents=True, exist_ok=resume, mode=0o700)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this pipeline run") from exc
        private = output / "private"
        private.mkdir(exist_ok=True, mode=0o700)
        configuration = private / "configuration.json"
        if resume:
            if json.loads(configuration.read_text()) != config.identity:
                raise ValueError("Pipeline resume configuration changed")
        else:
            write_json(configuration, config.identity)
        phase_path = private / "phase.json"
        if resume:
            phase = json.loads(phase_path.read_text())
            if phase not in (
                {"stage": "initializing"},
                {"stage": "searching"},
                {"stage": "complete"},
            ):
                raise ValueError("Unknown pipeline run phase")
        else:
            phase = {"stage": "initializing"}
            write_json(phase_path, phase)
        initializing = phase["stage"] == "initializing"
        access_path = private / "history-access"
        if not resume:
            access_path.write_text(secrets.token_hex(32))
            access_path.chmod(0o600)
        access_token = access_path.read_text()
        repository = RunRepository(output / "history", protected_access_token=access_token)
        if config.candidate["kind"] != "model":
            repository.create_run(
                config.run["id"],
                {
                    "schema": "alphahebe.pipeline-run.v1",
                    "configuration_digest": digest(config.identity),
                    "candidate_kind": config.candidate["kind"],
                    "task_adapter": config.task["adapter"],
                },
            )
        if resume and initializing:
            _require_unspent_initialization(repository, config.run["id"], private)
        context = {
            "output": output,
            "execution_dir": private / "executions",
            "resume": resume,
            "base_dir": config.base_dir,
            "config_dir": config.base_dir,
            "config": config,
            "model": config.models.get("target"),
            "repository": repository,
            "run_id": config.run["id"],
            "access_token": access_token,
            "initializing": initializing,
            "phase_path": phase_path,
        }
        task = compose_task(config, context)
        task.identity["implementation_digest"] = _implementation_digest()
        task_identity = private / "task-identity.json"
        if (
            resume
            and task_identity.exists()
            and json.loads(task_identity.read_text()) != task.identity
        ):
            raise ValueError("Pipeline task runtime identity changed")
        if not resume or (initializing and not task_identity.exists()):
            write_json(task_identity, task.identity)
        if session is None:
            optimizer_config = config.optimizer_config
            session = (
                ChatOptimizerSession(
                    optimizer_config,
                    state_path=private / "chat-budget.json",
                    scope=digest(config.identity),
                    resume=resume,
                )
                if isinstance(optimizer_config, ChatOptimizerConfig)
                else PiOptimizerSession(optimizer_config)
            )
            search_path = private / "search.json"
            completed_search = resume and search_path.exists() and _completed_search(search_path)
            if not completed_search:
                session.preflight()
        if isinstance(task, ModelTask):
            result = _run_model(config, task, session, context)
        else:
            result = _run_workflow(config, task, session, context)
        write_json(phase_path, {"stage": "complete"})
        return result

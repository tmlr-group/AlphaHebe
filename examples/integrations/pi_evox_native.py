"""One real Pi-harness RSI round on a frozen native EvoX benchmark.

Only candidate functions enter the macOS Seatbelt worker. The unmodified
upstream verifier runs outside that worker. Math and ADRS promotion repeats the
same objective; ARC additionally audits the selected harness on private labels.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import secrets
from contextlib import closing
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

from alphadiana.benchmarks.evox.benchmark import EvoXNativeBenchmark
from alphadiana.benchmarks.evox.catalog import (
    CANDIDATE_INPUT_CONTRACT,
    validate_native_task,
)
from alphadiana.harness.native_program import NativeProgramConfig, NativePythonRunner
from packaging.requirements import Requirement

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.integrations.diana.benchmarks.evox import resolve_catalog_task
from alphahebe.integrations.diana.harnesses.pi_target import (
    PiTargetDianaExecutor,
    PiTargetTrainingFeedback,
    validate_target_artifact,
)
from alphahebe.integrations.diana.runtime.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    EvaluationEnvelope,
)
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.optimization.methods.agent.gepa import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs import RunRepository
from alphahebe.runs.operations import export_artifact
from alphahebe.runs.search_journal import SearchJournal


def seed_harness():
    return {
        "name": "hebe_pi_target",
        "version": "1",
        "config": {
            "harness": {
                "schema": "alphahebe.pi-target-harness.v1",
                "system_prompt": (
                    "Solve the public task by producing a complete Python program. Preserve "
                    "its exact function interfaces and use only installed dependencies. "
                    "The program runs offline in a candidate-only sandbox; evaluator code, "
                    "private labels, credentials and other host files are unavailable. "
                    "Do not read environment variables, spawn processes, use networking or "
                    "attempt to alter scoring. Submit source without Markdown fences using "
                    "submit_answer. The verifier, not your program, computes the score."
                ),
                "stages": ["Solve the task and submit the complete Python program."],
                "submit_description": "Submit the complete Python source, without Markdown fences.",
            }
        },
    }


def execution_context(task, native, runtime):
    limits = asdict(native)
    limits.pop("python")
    dependencies = {}
    for declared in task["dependency_requirements"]:
        requirement = Requirement(declared)
        resolved = version(requirement.name)
        if resolved not in requirement.specifier:
            raise ValueError(f"Installed {requirement.name} does not satisfy {declared}")
        dependencies[requirement.name] = resolved
    return "Fixed candidate execution contract: " + json.dumps(
        {
            "interface": task["interface"],
            "dependencies": dependencies,
            "runtime_schema": runtime["schema"],
            "resources": limits,
            "public_helpers": sorted(task["helper_files"]),
            "arguments": CANDIDATE_INPUT_CONTRACT,
            "network": "denied",
            "filesystem": "scratch-only writes; explicit public helpers and runtime reads",
            "verifier": "original upstream verifier outside candidate process",
            "output": "complete Python source with the required function/class interface",
        },
        sort_keys=True,
    )


def envelope(task, authority, native, runtime, timeout):
    validate_native_task(task, authority)
    return EvaluationEnvelope(
        {
            "benchmark_name": "evox_native",
            "benchmark_config": {"task": task, "authority": authority},
            "scorer_name": "evox_native",
            "scorer_config": {"native": asdict(native), "runtime_identity": runtime},
            "max_concurrent": 1,
            "task_retries": 0,
            "num_samples": 1,
        },
        imports=("alphadiana.benchmarks.evox.benchmark", "alphadiana.benchmarks.evox.scorer"),
        timeout_seconds=timeout,
    )


def export_selected(repository, version, path, adapter):
    if not path.exists():
        export_artifact(repository, version.version_id, path)
    else:
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["version"] != json.loads(json.dumps(asdict(version))):
            raise ValueError("Existing export differs from the selected artifact")
        payload = repository.load_payload(version.version_id)
        if (path / "payload.bin").read_bytes() != payload.content:
            raise ValueError("Existing export payload differs from the retained CAS bytes")
    write_json(path / "agent.json", adapter.read_config(version))


def promotion_delivery(result):
    """Validate the controller's terminal decision without retrying evidence.

    Failed Diana evidence has a configured evaluator digest, not the resolved
    dataset-bound digest of complete evidence. Journals already enforce its
    execution/envelope binding; do not compare these unlike digest forms.
    """
    if (
        result.candidate_version is None
        or result.incumbent is None
        or result.candidate is None
        or result.incumbent.status != "complete"
    ):
        raise RuntimeError(f"RSI did not complete: {result.reason}; inspect private evidence")
    selected = "candidate" if result.promoted else "incumbent"
    expected_version = result.candidate_version if result.promoted else result.incumbent_version
    if result.selected != selected or result.selected_version != expected_version:
        raise RuntimeError("Controller selection contradicts its retained artifact")
    rejected = result.reason == "candidate_failed" and result.candidate.status == "failed"
    if rejected:
        if result.promoted:
            raise RuntimeError("A failed candidate cannot be promoted")
        outcome, completion_status = "rejected", "completed_with_rejected_candidate"
    else:
        if (
            result.candidate.status != "complete"
            or result.reason not in {"higher_promotion_score", "tie", "no_improvement"}
            or result.promoted != (result.reason == "higher_promotion_score")
            or result.incumbent.evaluator_digest != result.candidate.evaluator_digest
        ):
            raise RuntimeError(f"RSI did not complete: {result.reason}; inspect private evidence")
        outcome = "promoted" if result.promoted else "retained"
        completion_status = "completed"
    return (
        selected,
        outcome,
        {
            "completion_status": completion_status,
            "incumbent_promotion_status": result.incumbent.status,
            "candidate_promotion_status": result.candidate.status,
            "candidate_promotion_score": result.candidate.score,
            "candidate_promotion_error": result.candidate.error,
        },
    )


def run(args):
    catalog = json.loads(args.catalog.read_text())
    task_spec = resolve_catalog_task(
        next(task for task in catalog["tasks"] if task["id"] == args.task),
        args.catalog.resolve().parent,
    )
    native = NativeProgramConfig(**json.loads(args.native_config.read_text()))
    with closing(NativePythonRunner(native)) as candidate_runtime:
        runtime = candidate_runtime.preflight()
    optimizer_config = PiOptimizerConfig(**json.loads(args.optimizer_config.read_text()))
    target = replace(
        PiOptimizerConfig(**json.loads(args.target_config.read_text())),
        isolate_process_group=False,
        require_tool_call=True,
    )
    session = PiOptimizerSession(optimizer_config)
    session.preflight()
    PiOptimizerSession(target).preflight()
    envelopes = {
        authority: envelope(task_spec, authority, native, runtime, args.evaluation_timeout)
        for authority in ("search", "promotion")
    }
    task = EvoXNativeBenchmark().load_tasks(envelopes["search"].configuration["benchmark_config"])[
        0
    ]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume, mode=0o700)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(args, task_spec, task, native, runtime, session, target, envelopes)


def _run_locked(args, task_spec, task, native, runtime, session, target, envelopes):
    output = args.output.resolve()
    private = output / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    access_path = private / "history-access"
    if not args.resume:
        with access_path.open("x") as stream:
            access_path.chmod(0o600)
            stream.write(secrets.token_hex(32))
    token = access_path.read_text()
    repository = RunRepository(output / "history", protected_access_token=token)
    run_id = "pi-native-" + args.task
    policy = StructuredMutationPolicy(
        frozenset(
            ConfigSelector(("config", "harness", field))
            for field in ("system_prompt", "stages", "submit_description")
        )
    )
    adapter = ConfigurationArtifactAdapter(repository, run_id, policy=policy, method_id=run_id)
    method_adapter = ConfigurationFileAdapter(adapter, validate_target_artifact)
    seed = seed_harness()
    context = execution_context(task_spec, native, runtime)
    executors = {
        authority: PiTargetDianaExecutor(
            private / authority, value, target=target, execution_context=context
        )
        for authority, value in envelopes.items()
    }
    identity = {
        "task": args.task,
        "method": "gepa",
        "iterations": 1,
        "search": executors["search"].identity,
        "promotion": executors["promotion"].identity,
        "optimizer": dict(session.identity),
        "baseline_digest": adapter.candidate_digest(seed),
        "promotion_protocol": "same-objective-independent-reexecution-not-heldout",
        "final_held_out": "final_held_out" in task_spec.get("mode_bindings", {}),
    }
    repository.create_run(run_id, identity)
    binding = json.loads(json.dumps(asdict(executors["search"].target), default=str))
    binding_path = private / "target-config.json"
    if args.resume:
        if not binding_path.is_file() or json.loads(binding_path.read_text()) != binding:
            raise ValueError("Private target replay binding changed")
    else:
        write_json(binding_path, binding)
    baseline = adapter.seed(seed)
    journals, collectors = {}, {}
    for authority, executor in executors.items():
        write_json(private / f"{authority}-evaluation.json", asdict(envelopes[authority]))
        journal = SearchJournal(private / f"{authority}-calls.json", identity, resume=args.resume)
        journals[authority] = journal
        collectors[authority] = JournalEvidenceCollector(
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
            access_token=token if authority == "promotion" else None,
        )
    feedback = PiTargetTrainingFeedback(collectors["search"], executors["search"])
    leaf = (
        collectors["search"],
        lambda evidence: {"execution": feedback(SearchTrialFeedback.from_execution(evidence))},
    )
    batches = TaskBatchCollector(
        {"train": {task.task_id: leaf}, "selection": {task.task_id: leaf}},
        identity=feedback.identity,
    )
    method = AgentWorkflowOptimizer(
        method="gepa",
        session=session,
        artifact_adapter=method_adapter,
        objective=(
            "Optimize the target Pi agent's DECLARATIVE HARNESS, not its generated solver. "
            "Only agent.json config.harness.system_prompt, stages and submit_description may "
            "change; preserve all other fields. One to three stages are permitted; only the "
            "last can submit_answer. Do not embed precomputed solutions or solver code in "
            "the harness. Inspect actual target inputs, generated programs and public training "
            "verdicts, reflect on a concrete failure, then evaluate a changed harness. There "
            "is exactly ONE ordered controller-owned RSI round; complete its required tools. "
            "A genuine no-improvement outcome is valid. Promotion independently reruns the "
            "same public objective. ARC private labels are audited only after selection.\n\n"
            "Public task:\n" + task.problem + "\n\n" + context
        ),
        feedback=batches.feedback,
        feedback_identity=batches.identity,
        gepa_config=GEPASearchConfig(
            (task.task_id,), (task.task_id,), 1, use_merge=False, max_iterations=1
        ),
        journal=SearchJournal(private / "method-calls.json", identity, resume=args.resume),
        trial_timeout_s=args.evaluation_timeout,
        max_tool_calls=64,
        termination_mode="controller",
        controller_session_rollover=True,
    )
    result = WorkflowOptimizationController(
        method,
        adapter,
        budget=TrialBudget(4),
        mutation_policy=policy,
        search_collector=batches,
        promotion_collector=collectors["promotion"],
        repository=repository,
        run_id=run_id,
    ).run(baseline)
    write_json(output / "result.json", result.to_record())
    promotion_summary = {
        "completion_status": "completed",
        "incumbent_promotion_status": "complete",
        "candidate_promotion_status": "not_run",
        "candidate_promotion_score": None,
        "candidate_promotion_error": None,
    }
    if result.reason == "no_change":
        measured = collectors["promotion"].collect(baseline, "incumbent")
        if measured.status != "complete":
            raise RuntimeError("Independent baseline promotion execution failed")
        selected_score = measured.score
        selected_execution = collectors["promotion"].execution_id_for("incumbent")
    else:
        selected, outcome, promotion_summary = promotion_delivery(result)
        selected_execution = collectors["promotion"].execution_id_for(selected)
        selected_score = result.candidate.score if result.promoted else result.incumbent.score
        repository.record_promotion(
            run_id=run_id,
            incumbent_execution_id=collectors["promotion"].execution_id_for("incumbent"),
            candidate_execution_id=collectors["promotion"].execution_id_for("candidate"),
            selected_version_id=result.selected_version.version_id,
            outcome=outcome,
            reason=result.reason,
            idempotency_key="final-promotion",
        )
    for journal in journals.values():
        journal.finish()
    export_selected(repository, result.selected_version, output / "selected", adapter)
    summary = {
        **promotion_summary,
        "task": args.task,
        "iterations": 1,
        "reason": result.reason,
        "promoted": result.promoted,
        "trial_count": result.trial_count,
        "selected_version": result.selected_version.version_id,
        "selected_execution": selected_execution,
        "selected_score": selected_score,
        "identity_digest": digest(identity),
        "promotion_protocol": identity["promotion_protocol"],
    }
    if identity["final_held_out"]:
        final_envelope = envelope(
            task_spec, "final_held_out", native, runtime, args.evaluation_timeout
        )
        write_json(private / "held-out-evaluation.json", asdict(final_envelope))
        final_executor = PiTargetDianaExecutor(
            private / "final-held-out", final_envelope, target=target, execution_context=context
        )
        final_identity = {**final_executor.identity, "purpose": "final-held-out-audit-only"}
        final_path = private / "final-held-out-calls.json"
        final_journal = SearchJournal(
            final_path, final_identity, resume=args.resume and final_path.exists()
        )
        final_collector = JournalEvidenceCollector(
            RepositoryEvidenceCollector(
                DianaEvidenceCollector(repository, final_executor),
                repository,
                run_id=run_id,
                authority="promotion",
                envelope=final_identity,
            ),
            final_journal,
            repository,
            run_id,
            "promotion",
            access_token=token,
        )
        held_out = final_collector.collect(result.selected_version, "final-held-out")
        if held_out.status != "complete":
            raise RuntimeError("Selected harness held-out audit did not complete")
        summary["held_out_score"] = held_out.score
        summary["held_out_execution"] = final_collector.execution_id_for("final-held-out")
        final_journal.finish()
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "native-config", "optimizer-config", "target-config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--evaluation-timeout", type=float, default=1800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

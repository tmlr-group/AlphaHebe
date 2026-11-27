"""Use a real Pi Agent and GEPA/Meta-Harness Skills on official Circle Packing.

The candidate runs in an offline resource-limited container. Diana independently
checks its numeric packing with the pinned SkyDiscover geometric predicate.
Final promotion repeats the same n=26 objective; it is NOT held-out validation.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import secrets
import shutil
from dataclasses import asdict
from pathlib import Path

from alphadiana.benchmarks.evox_problems import EvoXProblemsBenchmark

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.integrations.diana.benchmarks.evox import EvoXTrainingFeedback
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.integrations.diana.harnesses.source_submission import (
    SourceSubmissionDianaExecutor,
)
from alphahebe.integrations.diana.runtime.artifacts import (
    ConfigurationArtifactAdapter,
    canonical_bytes,
)
from alphahebe.integrations.diana.runtime.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
    resolve_image,
)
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

REVISION = "700711ec4c37d0be677456f66d38461310c0bcf8"
PROBLEM = "benchmarks/math/circle_packing"


def target_execution_context(envelope):
    """Public benchmark contract supplied by this example, not the generic Pi agent."""
    scorer = envelope.configuration["scorer_config"]
    return (
        "Fixed execution contract: submit complete Python source without Markdown fences, "
        "defining run_packing() and returning [centers, radii, reported_sum] for 26 circles "
        "inside the unit square. Only numeric geometry is independently scored; the declared "
        "sum is ignored. The program runs offline with a read-only root and bounded /tmp. "
        "Installed dependencies and resource limits are fixed: "
        + json.dumps(
            {
                "dependencies": dict(scorer["runtime_identity"]["dependencies"]),
                "resources": {
                    key: scorer["container"][key]
                    for key in (
                        "cpus",
                        "memory_mb",
                        "pids",
                        "tmpfs_mb",
                        "output_bytes",
                        "timeout_seconds",
                    )
                },
            },
            sort_keys=True,
        )
    )


def benchmark_envelope(
    repository: Path, timeout: float, *, container, runtime_identity
) -> EvaluationEnvelope:
    return EvaluationEnvelope(
        {
            "benchmark_name": "evox_problems",
            "scorer_name": "circle_packing_container",
            "scorer_config": {"container": asdict(container), "runtime_identity": runtime_identity},
            "benchmark_config": {
                "repository_path": str(repository.resolve()),
                "revision": REVISION,
                "problems": [
                    {
                        "id": "circle_packing",
                        "path": PROBLEM,
                        # The upstream directory also has a Docker evaluator.
                        "evaluator": f"{PROBLEM}/evaluator.py",
                        "mode": "train",
                    }
                ],
            },
            "max_concurrent": 1,
            "task_retries": 0,
            "num_samples": 1,
        },
        imports=(
            "alphadiana.benchmarks.evox_problems",
            "alphadiana.benchmarks.circle_packing_container",
        ),
        timeout_seconds=timeout,
    )


def ordered_search_config(args, task_id):
    """Bind controller rounds to the existing ordered GEPA protocol."""
    controlled = getattr(args, "controller_termination", False)
    return GEPASearchConfig(
        (task_id,),
        (task_id,),
        1,
        use_merge=not controlled,
        max_iterations=args.iterations if controlled else None,
    )


def run(args, *, session=None):
    """Compose trusted controllers; injected sessions are for contract tests only."""
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    if getattr(args, "controller_termination", False) and (
        not getattr(args, "gepa_classic", False) or args.method != "gepa"
    ):
        raise ValueError("--controller-termination requires --method gepa --gepa-classic")
    if not math.isfinite(args.evaluation_timeout) or args.evaluation_timeout <= 0:
        raise ValueError("evaluation_timeout must be positive and finite")
    SourceWorkspaceMaterializer.validate_export_location(args.output / "selected" / "source")
    if args.evaluation_timeout <= args.candidate_timeout + 30:
        raise ValueError("evaluation_timeout must exceed candidate_timeout by more than 30 seconds")
    node = shutil.which(args.node)
    if node is None:
        raise ValueError("Configured Node executable is unavailable")
    sdk_path = args.sdk_path.resolve() if args.sdk_path else None
    auth_file = args.codex_auth_file.resolve() if args.codex_auth_file else None
    docker = shutil.which(args.docker)
    if docker is None:
        raise ValueError("Configured Docker executable is unavailable")
    image = resolve_image(args.container_image, docker=docker, docker_host=args.docker_host)
    container = ContainerProgramConfig(
        image=image,
        docker=docker,
        docker_host=args.docker_host,
        cpus=args.container_cpus,
        memory_mb=args.container_memory_mb,
        pids=args.container_pids,
        tmpfs_mb=args.container_tmpfs_mb,
        timeout_seconds=args.candidate_timeout,
    )
    runtime = DockerPythonRunner(container).preflight()
    if not all(runtime["dependencies"].get(name) for name in ("numpy", "scipy")):
        raise ValueError("Circle Packing image must provide NumPy and SciPy")
    envelope = benchmark_envelope(
        args.benchmark_repository,
        args.evaluation_timeout,
        container=container,
        runtime_identity=runtime,
    )
    # This validates the clean upstream commit and pins all result-affecting
    # benchmark assets before the optimizer model is contacted.
    benchmark_config = json.loads(canonical_bytes(envelope.configuration["benchmark_config"]))
    task = EvoXProblemsBenchmark().load_tasks(benchmark_config)[0]
    target = None
    if args.target == "pi-harness":
        if not args.target_provider or not args.target_model:
            raise ValueError("pi-harness requires explicit --target-provider and --target-model")
        target = PiOptimizerConfig(
            provider=args.target_provider,
            model=args.target_model,
            node=node,
            sdk_path=sdk_path,
            api_key_env=args.api_key_env,
            codex_auth_file=auth_file,
            base_url=args.base_url,
            api=args.api,
            thinking_level=args.thinking_level,
            timeout_seconds=args.target_agent_timeout,
            max_tokens=args.max_tokens,
            http_proxy=args.http_proxy,
            isolate_process_group=False,
            require_tool_call=True,
        )
        if args.evaluation_timeout <= 3 * target.timeout_seconds + args.candidate_timeout + 30:
            raise ValueError(
                "evaluation_timeout must cover three target stages plus container time"
            )
        source_file = None
        seed = {
            "name": "hebe_pi_target",
            "version": "1",
            "config": {
                "harness": {
                    "schema": "alphahebe.pi-target-harness.v1",
                    "system_prompt": (
                        "You solve public programming and mathematical tasks. Produce correct, "
                        "efficient Python using NumPy and SciPy when useful. The submit_answer "
                        "tool accepts the complete source as text, without Markdown fences. "
                        "Preserve the requested function interface. Code runs offline with "
                        "a read-only root, no host files or credentials, and fixed resource limits."
                    ),
                    "stages": ["Solve the task and submit the complete Python program."],
                    "submit_description": (
                        "Submit the complete Python source for independent execution."
                    ),
                }
            },
        }
    else:
        source_file = task.metadata["initial_program"]
        seed = SourceTree(
            REVISION,
            {source_file: (args.benchmark_repository.resolve() / source_file).read_bytes()},
        )
    if session is None:
        session = PiOptimizerSession(
            PiOptimizerConfig(
                provider=args.provider,
                model=args.model,
                node=node,
                sdk_path=sdk_path,
                api_key_env=args.api_key_env,
                codex_auth_file=auth_file,
                base_url=args.base_url,
                api=args.api,
                thinking_level=args.thinking_level,
                timeout_seconds=args.agent_timeout,
                max_tokens=args.max_tokens,
                http_proxy=args.http_proxy,
                auto_compaction=getattr(args, "auto_compaction", False),
                max_request_bytes=getattr(args, "max_request_bytes", None),
            )
        )
        session.preflight()
    if target is not None:
        PiOptimizerSession(target).preflight()
    output = args.output.resolve()
    if args.resume and not output.is_dir():
        raise FileNotFoundError("Resume output is missing")
    output.mkdir(parents=True, exist_ok=args.resume, mode=0o700)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this optimization run") from exc
        return _run_locked(args, session, envelope, task, seed, source_file, output, target=target)


def _run_locked(args, session, envelope, task, seed, source_file, output, *, target=None):
    private = output / "private"
    private.mkdir(exist_ok=True, mode=0o700)
    access_path = private / "history-access"
    if not args.resume:
        with access_path.open("x") as stream:
            access_path.chmod(0o600)
            stream.write(secrets.token_hex(32))
    access_token = access_path.read_text()
    repository = RunRepository(output / "history", protected_access_token=access_token)
    run_id = f"pi-{args.target}-{args.method}"
    if target is not None:
        from alphahebe.integrations.diana.harnesses.pi_target import (
            PiTargetDianaExecutor,
            PiTargetTrainingFeedback,
            validate_target_artifact,
        )

        policy = StructuredMutationPolicy(
            frozenset(
                ConfigSelector(("config", "harness", field))
                for field in ("system_prompt", "stages", "submit_description")
            )
        )
        adapter = ConfigurationArtifactAdapter(repository, run_id, policy=policy, method_id=run_id)
        method_adapter = ConfigurationFileAdapter(adapter, validate_target_artifact)
        method_adapter.files(seed)
        executors = [
            PiTargetDianaExecutor(
                private / authority,
                envelope,
                target=target,
                execution_context=target_execution_context(envelope),
            )
            for authority in ("search", "promotion")
        ]
        feedback_type = PiTargetTrainingFeedback
    else:
        policy = SourceMutationPolicy(frozenset({SourceSelector(source_file, "replace_file")}))
        adapter = SourceArtifactAdapter(
            repository, run_id, revision=REVISION, policy=policy, method_id=run_id
        )
        method_adapter = SourceFileAdapter(adapter.materializer)
        executors = [
            SourceSubmissionDianaExecutor(
                private / authority,
                envelope,
                materializer=adapter.materializer,
                source_file=source_file,
                trusted_source=False,
            )
            for authority in ("search", "promotion")
        ]
        feedback_type = EvoXTrainingFeedback
    identity = {
        "method": args.method,
        "target": args.target,
        "iterations": args.iterations,
        "gepa_classic": getattr(args, "gepa_classic", False),
        "controller_termination": getattr(args, "controller_termination", False),
        "max_tool_calls": getattr(args, "max_tool_calls", 128),
        "search": executors[0].identity,
        "promotion": executors[1].identity,
        "optimizer": dict(session.identity),
        "baseline_digest": adapter.candidate_digest(seed),
        "benchmark_task": task.task_id,
        "promotion_protocol": "same-objective-independent-reexecution-not-heldout",
    }
    repository.create_run(run_id, identity)
    if target is not None:
        # Reject incompatible resume before touching the original replay binding.
        # Only references/paths, never credential values, belong in this private file.
        binding_path = private / "target-config.json"
        binding = json.loads(json.dumps(asdict(executors[0].target), default=str))
        if args.resume:
            if not binding_path.is_file() or canonical_bytes(
                json.loads(binding_path.read_text())
            ) != canonical_bytes(binding):
                raise ValueError("Recorded target replay binding differs or is missing")
        else:
            write_json(binding_path, binding)
    baseline = adapter.seed(seed)
    write_json(private / "evaluation.json", asdict(envelope))
    journals, collectors = [], []
    for authority, executor in zip(("search", "promotion"), executors, strict=True):
        journal = SearchJournal(private / f"{authority}-calls.json", identity, resume=args.resume)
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
            )
        )
    method_journal = SearchJournal(private / "method-calls.json", identity, resume=args.resume)
    feedback = feedback_type(
        collectors[0],
        executors[0],
        metric_keys=("sum_radii", "target_ratio", "validity", "combined_score", "eval_time"),
    )
    search_collector, search_feedback, gepa_config = collectors[0], feedback, None
    if getattr(args, "gepa_classic", False):
        if args.method == "meta-harness":
            raise ValueError("--gepa-classic requires gepa or auto")
        leaf = (
            collectors[0],
            lambda evidence: {"execution": feedback(SearchTrialFeedback.from_execution(evidence))},
        )
        search_collector = TaskBatchCollector(
            {"train": {task.task_id: leaf}, "selection": {task.task_id: leaf}},
            identity=feedback.identity,
        )
        search_feedback = search_collector.feedback
        gepa_config = ordered_search_config(args, task.task_id)
    mutation_instructions = (
        "Optimize the target Pi Agent's DECLARATIVE HARNESS, not its solution program. "
        "Only agent.json config.harness.system_prompt, stages and submit_description may change. "
        "Keep name, version, schema and all other fields unchanged. stages is a list of one "
        "to three nonempty instruction strings: each launches a fresh target Pi session, sees "
        "the public task plus prior stage outputs; only the last has submit_answer(text). "
        "Earlier stages may plan or critique but have no tools. You may change the number "
        "or order of stages, prompts and submission-tool instructions. The target model, "
        "transport, permissions and tool implementation are fixed. Do not embed precomputed "
        "solutions or Python solver source in this harness. The target Agent must generate "
        "its own program. Inspect its actual rendered inputs and execution outputs in feedback. "
        "Final promotion reruns both harnesses with fresh target model calls and generated "
        "programs; it does not merely replay stored solver code.\n"
        if target is not None
        else "Only the supplied program may change. Preserve run_packing(). "
    )
    method = AgentWorkflowOptimizer(
        method=args.method,
        session=session,
        artifact_adapter=method_adapter,
        objective=(
            mutation_instructions + "\nPublic task:\n" + task.problem + "\n"
            "Use only installed dependencies; do not read files, environment variables, "
            "network, evaluator internals, or other processes. Return a genuine packing. "
            "No score fabrication or evaluator modifications. The benchmark's final "
            "check repeats this same objective and is not a held-out split.\n"
            "Candidate execution constraints (not the optimizer's model context): "
            + json.dumps(
                {
                    "resources": {
                        key: envelope.configuration["scorer_config"]["container"][key]
                        for key in (
                            "cpus",
                            "memory_mb",
                            "pids",
                            "tmpfs_mb",
                            "output_bytes",
                            "timeout_seconds",
                        )
                    },
                    "network": "none",
                    "filesystem": "read-only except bounded /tmp",
                    "image_dependencies": dict(
                        envelope.configuration["scorer_config"]["runtime_identity"]["dependencies"]
                    ),
                    "output": (
                        "JSON-serializable [centers, radii, reported_sum]; "
                        "numeric geometry is independently verified"
                    ),
                }
            )
        ),
        feedback=search_feedback,
        feedback_identity=search_collector.identity if gepa_config else feedback.identity,
        gepa_config=gepa_config,
        journal=method_journal,
        trial_timeout_s=args.evaluation_timeout,
        max_tool_calls=getattr(args, "max_tool_calls", 128),
        termination_mode="controller"
        if getattr(args, "controller_termination", False)
        else "agent",
        controller_session_rollover=getattr(args, "controller_termination", False),
    )
    result = WorkflowOptimizationController(
        method,
        adapter,
        budget=TrialBudget(args.iterations * (3 if gepa_config else 1) + 1),
        mutation_policy=policy,
        search_collector=search_collector,
        promotion_collector=collectors[1],
        repository=repository,
        run_id=run_id,
    ).run(baseline)
    write_json(output / "result.json", result.to_record())
    if result.reason == "no_change":
        measured = collectors[1].collect(baseline, "incumbent")
        if measured.status != "complete":
            raise RuntimeError("Independent baseline reexecution failed; inspect private evidence")
        selected_execution = collectors[1].execution_id_for("incumbent")
        selected_score = measured.score
    else:
        if (
            result.candidate_version is None
            or result.incumbent is None
            or result.candidate is None
            or result.incumbent.status != "complete"
            or result.candidate.status != "complete"
        ):
            raise RuntimeError(f"Optimization did not complete: {result.reason}; see result.json")
        selected = "candidate" if result.promoted else "incumbent"
        selected_execution = collectors[1].execution_id_for(selected)
        selected_score = result.candidate.score if result.promoted else result.incumbent.score
        repository.record_promotion(
            run_id=run_id,
            incumbent_execution_id=collectors[1].execution_id_for("incumbent"),
            candidate_execution_id=collectors[1].execution_id_for("candidate"),
            selected_version_id=result.selected_version.version_id,
            outcome="promoted" if result.promoted else "retained",
            reason=result.reason,
            idempotency_key="final-promotion",
        )
    for journal in journals:
        journal.finish()
    selected_path = output / "selected"
    if not selected_path.exists():
        export_artifact(repository, result.selected_version.version_id, selected_path)
    elif json.loads((selected_path / "manifest.json").read_text())["version"]["version_id"] != (
        result.selected_version.version_id
    ):
        raise ValueError("Existing export differs from the selected artifact")
    if target is None:
        source_path = selected_path / "source"
        if not source_path.exists():
            adapter.materializer.export(adapter.read_config(result.selected_version), source_path)
    else:
        write_json(selected_path / "agent.json", adapter.read_config(result.selected_version))
    summary = {
        "run_id": run_id,
        "method": args.method,
        "target": args.target,
        "reason": result.reason,
        "promoted": result.promoted,
        "trial_count": result.trial_count,
        "selected_version": result.selected_version.version_id,
        "selected_execution": selected_execution,
        "selected_score": selected_score,
        "score_definition": "valid sum_radii / 2.635, higher is better",
        "execution_backend": "candidate-container-trusted-host-geometry-v1",
        "promotion_protocol": identity["promotion_protocol"],
        "identity_digest": digest(identity),
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gepa", "meta-harness", "auto"), required=True)
    parser.add_argument("--target", choices=("program", "pi-harness"), default="program")
    parser.add_argument("--benchmark-repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target-provider", help="Required for --target pi-harness")
    parser.add_argument("--target-model", help="Required for --target pi-harness")
    parser.add_argument("--target-agent-timeout", type=float, default=120, help="Per target stage")
    parser.add_argument("--node", default="node")
    parser.add_argument("--sdk-path", type=Path)
    credentials = parser.add_mutually_exclusive_group(required=True)
    credentials.add_argument("--api-key-env")
    credentials.add_argument("--codex-auth-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--http-proxy", help="Explicit HTTP(S) proxy origin without credentials")
    parser.add_argument("--api", default="openai-completions")
    parser.add_argument("--thinking-level", default="off")
    parser.add_argument("--agent-timeout", type=float, default=600)
    parser.add_argument("--evaluation-timeout", type=float, default=600)
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Output cap for custom compatible endpoints only; unsupported by builtin Pi providers",
    )
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--max-tool-calls", type=int, default=128)
    parser.add_argument("--auto-compaction", action="store_true", help="Compact optimizer context")
    parser.add_argument("--max-request-bytes", type=int, help="Requires --auto-compaction")
    parser.add_argument(
        "--controller-termination",
        action="store_true",
        help=(
            "Require ordered GEPA controller termination after --iterations rounds; "
            "requires --gepa-classic, disables merge and permits session rollover"
        ),
    )
    parser.add_argument(
        "--gepa-classic",
        action="store_true",
        help="Use pinned classic GEPA; one public task is the batch unit",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--container-image", required=True, help="Already-built image; resolved to an immutable ID"
    )
    parser.add_argument("--docker", default="docker")
    parser.add_argument(
        "--docker-host", help="Explicit local unix:/// daemon socket; ambient settings are ignored"
    )
    parser.add_argument("--container-cpus", type=float, default=1.0)
    parser.add_argument("--container-memory-mb", type=int, default=512)
    parser.add_argument("--container-pids", type=int, default=64)
    parser.add_argument("--container-tmpfs-mb", type=int, default=64)
    parser.add_argument("--candidate-timeout", type=float, default=120)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()

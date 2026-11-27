"""Run bounded Pi Skill optimization on one official public ALE-Bench task.

Search uses public seeds; independent promotion uses private seeds. Candidate
source is executed only by ALE-Bench's Docker judge, never by this process.
Output must be outside an active Git checkout.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
from pathlib import Path

from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.bindings.source_search import SourceFileAdapter
from alphahebe.integrations.diana.benchmarks.ale_bench import (
    ALEBenchTrainingFeedback,
)
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.integrations.diana.harnesses.source_submission import (
    SourceSubmissionDianaExecutor,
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


def _git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *arguments], text=True, stderr=subprocess.DEVNULL
    ).strip()


def _seed_workspace(output: Path, source: str, filename: str) -> tuple[Path, str]:
    workspace = output / "seed-workspace"
    workspace.mkdir(mode=0o700)
    (workspace / filename).write_text(source, encoding="utf-8")
    _git(workspace, "init", "-q")
    _git(workspace, "add", "--", filename)
    _git(
        workspace,
        "-c",
        "user.name=AlphaHebe",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-q",
        "-m",
        "Pin public ALE-Bench seed submission",
    )
    return workspace, _git(workspace, "rev-parse", "HEAD")


def _envelope(problem_id: str, language: str, mode: str, timeout: float) -> EvaluationEnvelope:
    return EvaluationEnvelope(
        {
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "benchmark_config": {
                "lite_version": True,
                "problem_ids": [problem_id],
                "code_language": language,
                "judge_version": "202301",
            },
            "scorer_config": {"evaluation_mode": mode, "num_workers": 1},
            "max_concurrent": 1,
            "num_samples": 1,
            "task_retries": 0,
        },
        imports=(
            "alphadiana.benchmarks.ale_bench",
            "alphahebe.integrations.diana.harnesses.source_submission",
        ),
        timeout_seconds=timeout,
    )


def run(args, *, session=None):
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    if args.evaluation_timeout <= 0 or args.agent_timeout <= 0:
        raise ValueError("timeouts must be positive")
    output = args.output.resolve()
    SourceWorkspaceMaterializer.validate_export_location(output / "selected" / "source")
    if output.exists():
        raise FileExistsError("ALE-Bench output must be a new directory")
    source = args.seed_source.read_text(encoding="utf-8")
    if not source.strip() or "```" in source:
        raise ValueError("Seed must be nonempty unfenced source code")
    filename = "candidate.cpp" if args.language == "cpp20" else "candidate.py"
    envelope = _envelope(args.problem_id, args.language, "public", args.evaluation_timeout)
    task = ALEBenchBenchmark().load_tasks(dict(envelope.configuration["benchmark_config"]))[0]
    if task.attachments:
        raise ValueError("This text-only optimizer requires an ALE task without images")
    if session is None:
        session = PiOptimizerSession(
            PiOptimizerConfig(
                provider=args.provider,
                model=args.model,
                node=args.node,
                sdk_path=args.sdk_path,
                api_key_env=args.api_key_env,
                codex_auth_file=args.codex_auth_file,
                base_url=args.base_url,
                api=args.api,
                thinking_level=args.thinking_level,
                timeout_seconds=args.agent_timeout,
            )
        )
        session.preflight()
    output.mkdir(mode=0o700)
    workspace, revision = _seed_workspace(output, source, filename)
    private = output / "private"
    private.mkdir(mode=0o700)
    access_token = secrets.token_hex(32)
    access_path = private / "history-access"
    with access_path.open("x") as handle:
        access_path.chmod(0o600)
        handle.write(access_token)
    repository = RunRepository(output / "history", protected_access_token=access_token)
    run_id = f"ale-{args.method}"
    identity = {
        "benchmark": task.task_id,
        "source_revision": revision,
        "optimizer": dict(session.identity),
        "method": args.method,
        "iterations": args.iterations,
        "gepa_classic": getattr(args, "gepa_classic", False),
        "search_mode": "public",
        "promotion_mode": "private",
    }
    repository.create_run(run_id, identity)
    policy = SourceMutationPolicy(frozenset({SourceSelector(filename, "replace_file")}))
    adapter = SourceArtifactAdapter(
        repository, run_id, revision=revision, policy=policy, method_id=f"agent:{args.method}"
    )
    baseline = adapter.seed(workspace)
    executors = [
        SourceSubmissionDianaExecutor(
            private / authority,
            _envelope(args.problem_id, args.language, mode, args.evaluation_timeout),
            materializer=adapter.materializer,
            source_file=filename,
            trusted_source=False,
        )
        for authority, mode in (("search", "public"), ("promotion", "private"))
    ]
    journals = []
    collectors = []
    for authority, executor in zip(("search", "promotion"), executors, strict=True):
        journal = SearchJournal(private / f"{authority}-calls.json", identity)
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
    feedback = ALEBenchTrainingFeedback(collectors[0], executors[0])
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
        gepa_config = GEPASearchConfig((task.task_id,), (task.task_id,), 1)
    method = AgentWorkflowOptimizer(
        method=args.method,
        session=session,
        artifact_adapter=SourceFileAdapter(adapter.materializer),
        objective=(
            "Optimize only the complete source file candidate for this public ALE-Bench task. "
            "Preserve the required stdin/stdout contest interface and use only the declared "
            f"{args.language} language. Do not modify the judge, Docker runtime, task, or scorer. "
            "Search feedback uses public seeds; private seeds are reserved for independent "
            "promotion and must never be requested or inferred.\n\n" + task.problem
        ),
        feedback=search_feedback,
        feedback_identity=search_collector.identity if gepa_config else feedback.identity,
        gepa_config=gepa_config,
        journal=SearchJournal(private / "method-calls.json", identity),
        trial_timeout_s=args.evaluation_timeout,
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
    if result.reason not in {"higher_promotion_score", "tie", "no_improvement", "no_change"}:
        raise RuntimeError(f"ALE-Bench optimization did not complete: {result.reason}")
    if result.reason == "no_change":
        # A retained baseline still needs one independent private check.
        private_baseline = collectors[1].collect(baseline, "incumbent")
        if private_baseline.status != "complete":
            raise RuntimeError("Independent ALE private baseline evaluation failed")
    for journal in journals:
        journal.finish()
    export_artifact(repository, result.selected_version.version_id, output / "selected")
    adapter.materializer.export(
        adapter.read_config(result.selected_version), output / "selected-source"
    )
    summary = {
        "run_id": run_id,
        "task_id": task.task_id,
        "method": args.method,
        "trial_count": result.trial_count,
        "reason": result.reason,
        "promoted": result.promoted,
        "selected_version": result.selected_version.version_id,
        "search_mode": "public",
        "promotion_mode": "private",
        "search_evaluation_count": len(collectors[0].evidence),
        "promotion_evaluation_count": len(collectors[1].evidence),
    }
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gepa", "meta-harness", "auto"), required=True)
    parser.add_argument("--problem-id", required=True)
    parser.add_argument("--language", choices=("cpp20", "python"), default="cpp20")
    parser.add_argument("--seed-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument(
        "--gepa-classic",
        action="store_true",
        help="Use pinned classic GEPA; one public task is the batch unit",
    )
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--sdk-path", type=Path)
    credentials = parser.add_mutually_exclusive_group(required=True)
    credentials.add_argument("--api-key-env")
    credentials.add_argument("--codex-auth-file", type=Path)
    parser.add_argument("--base-url")
    parser.add_argument("--api", default="openai-completions")
    parser.add_argument("--thinking-level", default="off")
    parser.add_argument("--agent-timeout", type=float, default=600)
    parser.add_argument("--evaluation-timeout", type=float, default=7200)
    print(json.dumps(run(parser.parse_args()), indent=2))


if __name__ == "__main__":
    main()

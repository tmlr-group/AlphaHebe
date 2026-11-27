"""Constructed offline workflow-search demo; real AlphaDiana Runner and scorer.

The tiny deterministic search method and JSON-stdio harness are fixtures, not GEPA,
AFlow, or a claim of evaluation of an external production agent framework.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.integrations.bindings.source import (
    SourceMutation,
    SourceMutationPolicy,
    SourceSelector,
)
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter, SourceDianaExecutor
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RunRepository
from alphahebe.runs.operations import export_artifact

SOURCE = """import json, sys
PROMPT = "Return zero"
task = json.load(sys.stdin)
assert "ground_truth" not in task
left, right = map(int, task["problem"].split("+"))
answer = str(left + right) if "addition" in PROMPT else "0"
print(json.dumps({"answer": answer, "trajectory": []}))
"""


def git(root: Path, *arguments: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *arguments],
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def evaluation(task_id: str, problem: str, answer: str) -> EvaluationEnvelope:
    return EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "task_retries": 0,
            "benchmark_config": {
                "problems": [{"id": task_id, "problem": problem, "answer": answer}]
            },
            "num_samples": 1,
        }
    )


class FixtureSearch:
    """One bounded public search trial followed by an independent promotion gate."""

    method_id = "constructed-fixture-search"

    def __init__(self, materializer, selector):
        self.materializer, self.selector = materializer, selector

    def optimize(self, incumbent, *, budget, run_trial):
        assert budget.max_trials == 1
        candidate = self.materializer.materialize(
            incumbent,
            SourceMutation(
                self.selector,
                hashlib.sha256(b"Return zero").hexdigest(),
                "Perform addition",
            ),
        )
        feedback = run_trial.run(candidate, candidate_id="try-addition")
        # Feedback exposes only the search score/cost/diagnostics, never held-out gold.
        return WorkflowCandidateProposal(
            self.method_id,
            hashlib.sha256(self.materializer.dump(incumbent).content).hexdigest(),
            candidate,
            mutation_record={"operation": "replace_string", "symbol": "PROMPT"},
            search_record={"trial_id": feedback.candidate_id, "score": feedback.score},
        )


def run(output: Path) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    private = output / "private"
    private.mkdir(mode=0o700)
    search = evaluation("search-add", "2+3", "5")
    promotion = evaluation("heldout-add", "7+4", "11")
    evaluation_path = private / "promotion.json"
    evaluation_path.write_text(json.dumps(asdict(promotion), indent=2))
    repository = RunRepository(output / "history")
    selector = SourceSelector("agent.py", "replace_string", "PROMPT")
    policy = SourceMutationPolicy(frozenset({selector}))
    with tempfile.TemporaryDirectory(prefix="alphahebe-fixture-") as temporary:
        workspace = Path(temporary)
        (workspace / "agent.py").write_text(SOURCE)
        git(workspace, "init")
        git(workspace, "add", "agent.py")
        git(
            workspace,
            "-c",
            "user.name=AlphaHebe fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            "Constructed JSON-stdio harness fixture",
        )
        revision = git(workspace, "rev-parse", "HEAD")
        from alphahebe.integrations.bindings.source import SourceWorkspaceMaterializer

        materializer = SourceWorkspaceMaterializer(revision, policy)
        search_executor = SourceDianaExecutor(
            private / "search",
            search,
            materializer=materializer,
            argv=("{python}", "agent.py"),
            trusted_source=True,
        )
        promotion_executor = SourceDianaExecutor(
            private / "promotion",
            promotion,
            materializer=materializer,
            argv=("{python}", "agent.py"),
            trusted_source=True,
        )
        repository.create_run(
            "offline-source",
            {
                "example": "constructed-offline-fixture",
                "method": FixtureSearch.method_id,
                "model": "none; deterministic source fixture",
                "seed": "not stochastic",
                "harness_revision": revision,
                "search": search_executor.identity,
                "promotion": promotion_executor.identity,
            },
        )
        adapter = SourceArtifactAdapter(
            repository,
            "offline-source",
            revision=revision,
            policy=policy,
            method_id=FixtureSearch.method_id,
        )
        baseline = adapter.seed(workspace)
        collectors = [
            RepositoryEvidenceCollector(
                DianaEvidenceCollector(repository, executor),
                repository,
                run_id="offline-source",
                authority=authority,
                envelope=executor.identity,
            )
            for authority, executor in (
                ("search", search_executor),
                ("promotion", promotion_executor),
            )
        ]
        result = WorkflowOptimizationController(
            FixtureSearch(materializer, selector),
            adapter,
            budget=TrialBudget(max_trials=1),
            mutation_policy=policy,
            search_collector=collectors[0],
            promotion_collector=collectors[1],
            repository=repository,
            run_id="offline-source",
        ).run(baseline)
        if not result.promoted or result.candidate is None or result.candidate.score != 1:
            raise RuntimeError(f"Offline optimization failed: {result.reason}")
        assert (workspace / "agent.py").read_text() == SOURCE
        decision = repository.record_promotion(
            run_id="offline-source",
            incumbent_execution_id=collectors[1].execution_id_for("incumbent"),
            candidate_execution_id=collectors[1].execution_id_for("candidate"),
            selected_version_id=result.selected_version.version_id,
            outcome="promoted",
            reason=result.reason,
            idempotency_key="final-promotion",
        )
        export_artifact(repository, result.selected_version.version_id, output / "selected")
        summary = {
            "run_id": "offline-source",
            "selected_version": result.selected_version.version_id,
            "selected_execution": collectors[1].execution_id_for("candidate"),
            "baseline_version": baseline.version_id,
            "promotion_id": decision.decision_id,
            "score": result.candidate.score,
            "trial_count": result.trial_count,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    print(json.dumps(run(parser.parse_args().output), indent=2))

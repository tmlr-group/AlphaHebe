"""Constructed trusted source fixture through the real Diana runtime and scorer."""

import subprocess

import pytest

from alphahebe.artifacts import PromptCandidateProposal, PromptPatch, RolePromptTarget
from alphahebe.artifacts.prompt.proposal import text_digest
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter, SourceDianaExecutor
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle import PromptOptimizationController
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RunRepository


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def test_trusted_source_requires_a_finite_timeout_before_worker_setup(tmp_path):
    output = tmp_path / "private"
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "fixture", "problem": "public", "answer": "5"}]
            },
        },
        timeout_seconds=None,
    )
    materializer = SourceWorkspaceMaterializer(
        "a" * 40,
        SourceMutationPolicy(frozenset({SourceSelector("agent.py", "replace_file")})),
    )
    with pytest.raises(ValueError, match="positive finite evaluation timeout"):
        SourceDianaExecutor(
            output,
            envelope,
            materializer=materializer,
            argv=("{python}", "agent.py"),
            trusted_source=True,
        )
    assert not output.exists()


def test_source_prompt_promotion_uses_isolated_version(tmp_path, verify_fresh_history):
    active = tmp_path / "active"
    active.mkdir()
    original = """import json, sys
PROMPT = "Return zero"
task = json.load(sys.stdin)
assert "ground_truth" not in task and "answer" not in task
assert not task["metadata"]
answer = "5" if "addition" in PROMPT else "0"
print(json.dumps({"answer": answer}))
"""
    (active / "agent.py").write_text(original)
    git(active, "init")
    git(active, "add", "agent.py")
    git(
        active,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    revision = git(active, "rev-parse", "HEAD")
    repository = RunRepository(tmp_path / "history")
    repository.create_run("source", {"fixture": "constructed-json-stdio"})
    selector = SourceSelector("agent.py", "replace_string", "PROMPT")
    adapter = SourceArtifactAdapter(
        repository,
        "source",
        revision=revision,
        policy=SourceMutationPolicy(frozenset({selector})),
        prompt_slots={"solver": selector},
    )
    baseline = adapter.seed(active)
    evaluator = SourceDianaExecutor(
        tmp_path / "private",
        EvaluationEnvelope(
            {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "benchmark_config": {
                    "problems": [{"id": "addition", "problem": "2+3?", "answer": "5"}]
                },
                "task_retries": 0,
            }
        ),
        materializer=adapter.materializer,
        argv=("{python}", "agent.py"),
        trusted_source=True,
    )
    collector = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, evaluator),
        repository,
        run_id="source",
        authority="promotion",
        envelope=evaluator.identity,
    )

    class Method:
        target = RolePromptTarget("solver")

        def propose(self, incumbent):
            return PromptCandidateProposal(
                PromptPatch(
                    self.target,
                    text_digest(incumbent),
                    "Perform addition",
                    "fixture",
                )
            )

    result = PromptOptimizationController(
        Method(),
        adapter,
        promotion_collector=collector,
        repository=repository,
        run_id="source",
    ).run(baseline)
    assert result.promoted, result.to_record()
    assert result.incumbent.score == 0 and result.candidate.score == 1
    assert (active / "agent.py").read_text() == original
    assert git(active, "status", "--porcelain") == ""
    assert len(repository.list_versions("source")) == 2
    assert len(repository.list_executions("source")) == 2
    assert not list((tmp_path / "private").rglob("request.json"))
    from dataclasses import replace

    verify_fresh_history(repository, "source", replace(evaluator.envelope, imports=()), source=True)

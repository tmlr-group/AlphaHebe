"""Ordered examples must really execute and stay behind search authority."""

import pytest

from alphahebe import ExecutionEvidence, RunRepository
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.control.test_recording import _seed


class Leaf:
    def __init__(self, *, fail=False):
        self.calls = []
        self.fail = fail

    def collect(self, version, candidate_id, **kwargs):
        self.calls.append((candidate_id, kwargs))
        return ExecutionEvidence(
            candidate_id,
            "failed" if self.fail else "complete",
            artifact_digest=version.artifact_digest,
            score=None if self.fail else float(len(self.calls)),
            error="execution failed" if self.fail else None,
        )


def make_batches(leaf, projections):
    def project(evidence):
        projections.append(evidence.candidate_id)
        return {"input": "public input", "target": "training-only target"}

    return TaskBatchCollector(
        {split: {"x": (leaf, project)} for split in ("train", "selection")},
        identity={"dataset": "constructed"},
    )


def test_repeated_examples_execute_and_selection_never_projects_targets(tmp_path):
    version = _seed(RunRepository(tmp_path / "history"))
    leaf, projections = Leaf(), []
    batches = make_batches(leaf, projections)
    result = batches.collect_batch(
        version, "first", batch=SearchBatch("train", ("x", "x")), timeout_s=10
    )
    assert result.rewards == (1, 2)
    assert result.score == 1.5
    assert len(set(result.trajectory_refs)) == 2
    assert len(projections) == 2
    assert all(0 < kwargs["timeout_s"] <= 10 for _, kwargs in leaf.calls)
    feedback = batches.feedback(SearchTrialFeedback.from_execution(result))
    assert [x["target"] for x in feedback["examples"]] == ["training-only target"] * 2
    selected = batches.collect_batch(version, "second", batch=SearchBatch("selection", ("x",)))
    assert selected.rewards == (3,)
    assert len(projections) == 2
    assert "target" not in str(batches.feedback(SearchTrialFeedback.from_execution(selected)))


def test_unknown_ids_and_failed_examples_cannot_become_zero_scores(tmp_path):
    version = _seed(RunRepository(tmp_path / "history"))
    leaf = Leaf(fail=True)
    batches = make_batches(leaf, [])
    with pytest.raises(ValueError, match="unauthorized"):
        batches.collect_batch(version, "unknown", batch=SearchBatch("train", ("unknown",)))
    assert not leaf.calls
    with pytest.raises(RuntimeError, match="execution failed"):
        batches.collect_batch(version, "failed", batch=SearchBatch("train", ("x", "x")))
    assert len(leaf.calls) == 1
    assert not batches._feedback


def test_batch_repository_and_journal_replay_without_reexecution(tmp_path):
    repo = RunRepository(tmp_path / "history")
    version = _seed(repo)
    leaf = Leaf()
    batches = make_batches(leaf, [])
    recorded = RepositoryEvidenceCollector(
        batches,
        repo,
        run_id="run-1",
        authority="search",
        envelope={"fixture": True},
    )

    def collector(resume=False):
        return JournalEvidenceCollector(
            recorded,
            SearchJournal(tmp_path / "calls.json", {}, resume=resume),
            repo,
            "run-1",
            "search",
        )

    batch = SearchBatch("train", ("x", "x"))
    expected = collector().collect_batch(version, "candidate", batch=batch)
    assert collector(True).collect_batch(version, "candidate", batch=batch) == expected
    assert len(leaf.calls) == 2
    assert len(repo.list_executions("run-1")) == 1
    with pytest.raises(ValueError, match="differs from its recorded identity"):
        collector(True).collect_batch(version, "candidate", batch=SearchBatch("selection", ("x",)))
    assert len(leaf.calls) == 2
    protected = RepositoryEvidenceCollector(
        batches,
        repo,
        run_id="run-1",
        authority="promotion",
        envelope={},
    )
    with pytest.raises(ValueError, match="only to search"):
        protected.collect_batch(version, "protected", batch=batch)
    assert len(repo.list_executions("run-1")) == 1

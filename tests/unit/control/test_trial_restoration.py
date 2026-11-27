"""Actual controller restoration preserves execution identity, budget and lineage."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from alphahebe import ExecutionEvidence, RunRepository
from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.optimization.evidence import ExecutionCost, SearchTrialFeedback
from alphahebe.optimization.evidence.search import SearchNoSubmission
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.optimization.lifecycle.controller import TrialBudgetExceeded, _MeteredSearchTrials
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs import RepositoryError
from alphahebe.runs.search_journal import SearchJournal


@pytest.fixture
def lifecycle(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("restore-fixture", {"dataset": "constructed-public-fixture"})
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "system_prompt"))}))
    adapter = ConfigurationArtifactAdapter(repository, "restore-fixture", policy=policy)
    config = {
        "name": "direct_llm",
        "version": "fixture-model-v1",
        "config": {"system_prompt": "seed", "model": "fixed", "tools": []},
    }
    baseline = adapter.seed(config)

    class Leaf:
        def __init__(self):
            self.calls = []
            self.failed = False

        def collect(self, version, candidate_id, *, timeout_s=None):
            self.calls.append((version.version_id, candidate_id))
            return ExecutionEvidence(
                candidate_id,
                "failed" if self.failed else "complete",
                artifact_digest=version.artifact_digest,
                execution_digest="fixture-execution",
                evaluator_digest="fixture-runtime-v1",
                score=None if self.failed else 0.5,
                cost=ExecutionCost(model_calls=1, wall_seconds=2.5),
                error="fixture evaluation did not run" if self.failed else None,
            )

        def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
            evidence = self.collect(version, candidate_id, timeout_s=timeout_s)
            if evidence.status == "failed":
                return evidence
            return replace(
                evidence,
                rewards=(0.5,) * len(batch.example_ids),
                successes=(True,) * len(batch.example_ids),
                trajectory_refs=tuple(
                    f"fixture://occurrence-{i}" for i in range(len(batch.example_ids))
                ),
            )

    leaf = Leaf()

    def trials(
        *, resume=False, runtime="fixture-runtime-v1", max_trials=3, allow_failed_candidates=False
    ):
        recorded = RepositoryEvidenceCollector(
            leaf,
            repository,
            run_id="restore-fixture",
            authority="search",
            envelope={"runtime": runtime},
        )
        journal = SearchJournal(tmp_path / "calls.json", {"runtime": runtime}, resume=resume)
        collector = JournalEvidenceCollector(
            recorded, journal, repository, "restore-fixture", "search"
        )
        runner = _MeteredSearchTrials(
            incumbent_version=baseline,
            incumbent_config=config,
            adapter=adapter,
            search_collector=collector,
            budget=TrialBudget(max_trials=max_trials),
            mutation_policy=policy,
            allow_failed_candidates=allow_failed_candidates,
        )
        return runner, collector

    return SimpleNamespace(
        repository=repository,
        adapter=adapter,
        config=config,
        leaf=leaf,
        trials=trials,
        receipt_dir=tmp_path / "calls-receipts",
    )


def test_public_failed_candidate_becomes_no_submission(lifecycle):
    runner, _ = lifecycle.trials(allow_failed_candidates=True)
    runner.run(lifecycle.config, candidate_id="baseline")
    lifecycle.leaf.failed = True

    with pytest.raises(SearchNoSubmission, match="no official score"):
        runner.run(_candidate(lifecycle, "failed candidate"), candidate_id="candidate")

    assert lifecycle.repository.list_executions("restore-fixture")[-1].status == "failed"


def _candidate(lifecycle, prompt):
    candidate = deepcopy(lifecycle.config)
    candidate["config"]["system_prompt"] = prompt
    return candidate


def test_completed_restore_counts_once_and_restores_parent_for_new_child(lifecycle):
    first, _ = lifecycle.trials()
    baseline = first.run(lifecycle.config, candidate_id="baseline")
    parent = _candidate(lifecycle, "improved parent")
    measured_parent = first.run(parent, candidate_id="parent", parent_id="baseline")
    original_calls = list(lifecycle.leaf.calls)
    original_executions = lifecycle.repository.list_executions("restore-fixture")

    resumed, collector = lifecycle.trials(resume=True)
    assert (
        resumed.restore_trial(lifecycle.config, feedback=baseline, candidate_id="baseline")
        == baseline
    )
    assert (
        resumed.restore_trial(
            parent, feedback=measured_parent, candidate_id="parent", parent_id="baseline"
        )
        == measured_parent
    )
    assert resumed.trials_used == 2
    assert collector.journal.cursor == 2
    assert lifecycle.leaf.calls == original_calls
    assert lifecycle.repository.list_executions("restore-fixture") == original_executions

    child = _candidate(lifecycle, "improved child")
    resumed.run(child, candidate_id="child", parent_id="parent")
    executions = lifecycle.repository.list_executions("restore-fixture")
    parent_version = lifecycle.repository.get_version(executions[1].artifact_version_id)
    child_version = lifecycle.repository.get_version(executions[2].artifact_version_id)
    assert child_version.parent_version_ids == (parent_version.version_id,)
    assert resumed.trials_used == 3
    assert len(lifecycle.leaf.calls) == 3
    with pytest.raises(TrialBudgetExceeded):
        resumed.run(child, candidate_id="over-budget", parent_id="child")
    assert resumed.trials_used == 3
    assert len(lifecycle.leaf.calls) == 3


@pytest.mark.parametrize("batch", [None, SearchBatch("train", ("a", "a"))])
def test_pending_receipt_peek_then_restore_consumes_only_once(lifecycle, monkeypatch, batch):
    first, collector = lifecycle.trials()

    def interrupted_save(*_):
        raise SystemExit("result receipt saved before outer journal commit")

    monkeypatch.setattr(collector.journal, "_complete_call", interrupted_save)
    with pytest.raises(SystemExit):
        first.run(lifecycle.config, candidate_id="baseline", batch=batch)
    calls = list(lifecycle.leaf.calls)
    resumed, restored_collector = lifecycle.trials(resume=True)
    journal_bytes = restored_collector.journal.path.read_bytes()
    feedback = resumed.reconcile_trial(lifecycle.config, candidate_id="baseline", batch=batch)
    assert feedback.score == 0.5
    assert feedback.cost_seconds == 2.5
    assert resumed.trials_used == 0
    assert restored_collector.journal.cursor == 0
    assert restored_collector.journal.path.read_bytes() == journal_bytes
    if batch is not None:
        assert feedback.diagnostics == {
            "batch": {"split": "train", "example_ids": ("a", "a")},
            "scores": [0.5, 0.5],
            "evidence_ids": ["fixture://occurrence-0", "fixture://occurrence-1"],
        }
    assert (
        resumed.restore_trial(
            lifecycle.config, feedback=feedback, candidate_id="baseline", batch=batch
        )
        == feedback
    )
    assert resumed.trials_used == 1
    assert restored_collector.journal.cursor == 1
    assert restored_collector.journal.state["calls"][0]["status"] == "complete"
    assert lifecycle.leaf.calls == calls


@pytest.mark.parametrize("mismatch", ["candidate", "score", "cost", "diagnostics", "batch"])
@pytest.mark.parametrize("batch", [None, SearchBatch("train", ("a",))])
def test_invalid_restoration_keeps_budget_and_evidence_cursor_unconsumed(
    lifecycle, mismatch, batch
):
    first, _ = lifecycle.trials()
    measured = first.run(lifecycle.config, candidate_id="baseline", batch=batch)
    resumed, collector = lifecycle.trials(resume=True)
    candidate = lifecycle.config
    feedback = measured
    requested_batch = batch
    if mismatch == "candidate":
        candidate = _candidate(lifecycle, "different unmeasured candidate")
    elif mismatch == "score":
        feedback = replace(measured, score=1)
    elif mismatch == "cost":
        feedback = replace(measured, cost_seconds=0)
    elif mismatch == "diagnostics":
        feedback = replace(measured, diagnostics={"scores": [1]})
    else:
        requested_batch = SearchBatch("selection", ("a",))
    with pytest.raises((ValueError, RepositoryError)):
        resumed.restore_trial(
            candidate, feedback=feedback, candidate_id="baseline", batch=requested_batch
        )
    assert resumed.trials_used == 0
    assert collector.journal.cursor == 0
    assert len(lifecycle.leaf.calls) == 1
    assert (
        resumed.restore_trial(
            lifecycle.config, feedback=measured, candidate_id="baseline", batch=batch
        )
        == measured
    )
    assert resumed.trials_used == 1


def test_changed_runtime_is_refused_before_receipt_or_execution_reuse(lifecycle):
    first, _ = lifecycle.trials()
    first.run(lifecycle.config, candidate_id="baseline")
    with pytest.raises(ValueError, match="resume identity changed"):
        lifecycle.trials(resume=True, runtime="different-runtime")
    assert len(lifecycle.leaf.calls) == 1


@pytest.mark.parametrize("batch", [None, SearchBatch("train", ("a", "a"))])
def test_json_round_trip_feedback_restores_the_same_scalar_or_batch_measurement(lifecycle, batch):
    first, _ = lifecycle.trials()
    measured = first.run(lifecycle.config, candidate_id="baseline", batch=batch)
    serialized = SearchTrialFeedback(**json.loads(json.dumps(asdict(measured))))
    resumed, collector = lifecycle.trials(resume=True)
    assert (
        resumed.restore_trial(
            lifecycle.config, feedback=serialized, candidate_id="baseline", batch=batch
        )
        == serialized
    )
    assert resumed.trials_used == 1
    assert collector.journal.cursor == 1
    assert len(lifecycle.leaf.calls) == 1


@pytest.mark.parametrize("failed", [False, True])
def test_missing_or_failed_pending_receipt_cannot_become_zero_score(lifecycle, monkeypatch, failed):
    lifecycle.leaf.failed = failed
    first, collector = lifecycle.trials()

    def interrupted_save(*_):
        raise SystemExit("journal completion interrupted")

    monkeypatch.setattr(collector.journal, "_complete_call", interrupted_save)
    with pytest.raises(SystemExit):
        first.run(lifecycle.config, candidate_id="baseline")
    if not failed:
        next(lifecycle.receipt_dir.glob("*.json")).unlink()
    resumed, restored_collector = lifecycle.trials(resume=True)
    assert resumed.reconcile_trial(lifecycle.config, candidate_id="baseline") is None
    assert resumed.trials_used == 0
    assert restored_collector.journal.cursor == 0
    assert len(lifecycle.leaf.calls) == 1


def test_completed_failed_evidence_cannot_restore_a_fabricated_zero_score(lifecycle):
    lifecycle.leaf.failed = True
    first, _ = lifecycle.trials()
    with pytest.raises(ValueError, match="did not run"):
        first.run(lifecycle.config, candidate_id="baseline")
    resumed, collector = lifecycle.trials(resume=True)
    forged = SearchTrialFeedback(
        "trial-000001-baseline", lifecycle.adapter.candidate_digest(lifecycle.config), 0
    )
    with pytest.raises(ValueError, match="did not run"):
        resumed.restore_trial(lifecycle.config, feedback=forged, candidate_id="baseline")
    assert resumed.trials_used == 0
    assert collector.journal.cursor == 0
    assert len(lifecycle.leaf.calls) == 1


@pytest.mark.parametrize("split", ["train", "selection"])
@pytest.mark.parametrize("missing_tail", [False, True])
def test_task_batch_restore_rebuilds_feedback_and_consumes_leaf_receipts(
    lifecycle, split, missing_tail
):
    from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector

    projections = []

    def batch_trials(resume=False):
        runner, collector = lifecycle.trials(resume=resume)

        def project(evidence):
            # Real training projections read the reconciled owner's evidence cache.
            assert collector.evidence[evidence.candidate_id] == evidence
            projections.append(evidence.candidate_id)
            return {"target": "training-only", "public_input": "constructed"}

        batches = TaskBatchCollector(
            {s: {"a": (collector, project)} for s in ("train", "selection")},
            identity={"fixture": "durable-batches"},
        )
        runner._search_collector = batches
        return runner, batches, collector

    batch = SearchBatch(split, ("a", "a"))
    first, batches, original = batch_trials()
    measured = first.run(lifecycle.config, candidate_id="baseline", batch=batch)
    expected = batches.feedback(measured)
    calls = list(lifecycle.leaf.calls)
    if missing_tail:
        # Simulate an interrupted second occurrence without a canonical result.
        saved = json.loads(original.journal.path.read_text())
        tail = saved["state"]["calls"][-1]
        tail["status"] = "pending"
        del tail["result"]
        original._receipt_path(tail["request"]).unlink()
        saved["digest"] = digest(saved["state"])
        write_json(original.journal.path, saved)
    resumed, restored, collector = batch_trials(True)
    journal_bytes = collector.journal.path.read_bytes()
    recovered = resumed.reconcile_trial(lifecycle.config, candidate_id="baseline", batch=batch)
    assert collector.journal.cursor == resumed.trials_used == 0
    assert collector.journal.path.read_bytes() == journal_bytes
    assert len(projections) == (2 if split == "train" else 0)
    if missing_tail:
        assert recovered is None
        with pytest.raises(ValueError, match="persisted execution evidence"):
            resumed.restore_trial(
                lifecycle.config, feedback=measured, candidate_id="baseline", batch=batch
            )
        assert collector.journal.cursor == resumed.trials_used == 0
        assert collector.journal.path.read_bytes() == journal_bytes
        assert lifecycle.leaf.calls == calls
        assert not restored._feedback
        return
    assert recovered == measured
    with pytest.raises(ValueError, match="persisted execution evidence"):
        resumed.restore_trial(
            lifecycle.config,
            feedback=replace(measured, score=1),
            candidate_id="baseline",
            batch=batch,
        )
    assert collector.journal.cursor == resumed.trials_used == 0
    assert collector.journal.path.read_bytes() == journal_bytes
    resumed.restore_trial(lifecycle.config, feedback=measured, candidate_id="baseline", batch=batch)
    assert restored.feedback(measured) == expected
    assert collector.journal.cursor == 2
    assert resumed.trials_used == 1
    assert lifecycle.leaf.calls == calls
    assert len(projections) == (4 if split == "train" else 0)
    # The next fresh dispatch must follow the restored prefix rather than replay it.
    resumed.run(lifecycle.config, candidate_id="next", parent_id="baseline", batch=batch)
    assert len(lifecycle.leaf.calls) == 4
    collector.journal.finish()

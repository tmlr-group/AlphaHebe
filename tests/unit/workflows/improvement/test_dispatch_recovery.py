"""Dispatch intent and every declared count cap survive ambiguous delivery."""

from dataclasses import asdict, replace

import pytest

from alphahebe.optimization.control.improvement.contracts import ImprovementBudget, JobUsage
from alphahebe.optimization.control.improvement.tools import CampaignLedger, ToolError
from tests.fixtures.legacy_examples.workflows.fixtures import FixtureJobStore
from tests.unit.workflows.improvement.test_review_fixes import _backend_over, _payload, plan


@pytest.mark.parametrize(
    "axis", ["improver_calls", "diagnostics", "optimizer_calls", "target_measurements"]
)
def test_each_declared_count_is_checked_before_dispatch(tmp_path, axis):
    limits = dict(improver_calls=1, wall_seconds=60, target_measurements=1, training_steps=2)
    if axis == "improver_calls":
        limits[axis] = 0
    store = FixtureJobStore()
    engine = _backend_over(tmp_path, store, budget=ImprovementBudget(**limits))
    request = asdict(plan().budget)
    request[axis] = 1 if axis in {"diagnostics", "optimizer_calls"} else 2
    with pytest.raises(ToolError, match="budget"):
        engine.call("submit", _payload(plan(budget=ImprovementBudget(**request))))
    assert store.jobs == {}


def test_all_counts_reserve_and_settle_once_after_restart(tmp_path):
    class MeasuredStore(FixtureJobStore):
        def status(self, job_id):
            job = super().status(job_id)
            return replace(
                job,
                usage=JobUsage(
                    improver_calls=1,
                    diagnostics=1,
                    optimizer_calls=2,
                    target_measurements=1,
                    training_steps=1,
                ),
            )

    cap = ImprovementBudget(4, 60, diagnostics=4, optimizer_calls=5, target_measurements=4)
    request = ImprovementBudget(2, 60, diagnostics=3, optimizer_calls=4, target_measurements=2)
    store = MeasuredStore()
    first = _backend_over(tmp_path, store, budget=cap)
    submitted = first.call("submit", _payload(plan(budget=replace(request, training_steps=2))))
    assert first.budget_snapshot()["optimizer_calls"] == 1
    assert first.budget_snapshot()["diagnostics"] == 1
    recovered = _backend_over(tmp_path, store, budget=cap)
    assert recovered.budget_snapshot() == first.budget_snapshot()
    recovered.call("status", {"job_id": submitted["job_id"]})
    settled = recovered.budget_snapshot()
    assert settled["improver_calls"] == 3
    assert settled["optimizer_calls"] == 3
    assert settled["diagnostics"] == 3
    recovered.call("status", {"job_id": submitted["job_id"]})
    assert recovered.budget_snapshot() == settled
    assert _backend_over(tmp_path, store, budget=cap).budget_snapshot() == settled


@pytest.mark.parametrize("after_dispatch", [False, True])
def test_crash_at_worker_boundary_keeps_identity_and_budget(tmp_path, after_dispatch):
    class CrashingStore(FixtureJobStore):
        calls = 0

        def submit(self, request, job_id, run_id):
            self.calls += 1
            if after_dispatch:
                super().submit(request, job_id, run_id)
            raise KeyboardInterrupt("process stopped at dispatch boundary")

    cap = ImprovementBudget(1, 60, target_measurements=1, training_steps=2)
    store = CrashingStore()
    first = _backend_over(tmp_path, store, budget=cap)
    with pytest.raises(KeyboardInterrupt):
        first.call("submit", _payload(plan()))
    intent = next(entry for entry in first.entries() if entry.kind == "submission_intent")
    assert first.budget_snapshot()["improver_calls"] == 0
    recovered = _backend_over(tmp_path, store, budget=cap)
    assert recovered.budget_snapshot() == first.budget_snapshot()
    with pytest.raises(ToolError, match="budget"):
        recovered.call("submit", _payload(plan(total_steps=1)))
    if after_dispatch:
        assert recovered.call("submit", _payload(plan()))["job_id"] == intent.payload["job_id"]
    else:
        with pytest.raises(ToolError, match="reconciliation"):
            recovered.call("submit", _payload(plan()))
    assert store.calls == 1


def test_lost_dispatch_acknowledgement_reconciles_without_another_submit(tmp_path):
    class LostAckStore(FixtureJobStore):
        calls = 0

        def submit(self, request, job_id, run_id):
            self.calls += 1
            super().submit(request, job_id, run_id)
            raise RuntimeError("acknowledgement lost")

    store = LostAckStore()
    first = _backend_over(tmp_path, store)
    with pytest.raises(ToolError, match="reconcile"):
        first.call("submit", _payload(plan()))
    recovered = _backend_over(tmp_path, store)
    returned = recovered.call("submit", _payload(plan()))
    assert returned["job_id"] in store.jobs
    assert store.calls == 1
    assert not recovered._dispatch_pending
    assert _backend_over(tmp_path, store).budget_snapshot() == recovered.budget_snapshot()


def test_failed_intent_write_never_dispatches(tmp_path, monkeypatch):
    store = FixtureJobStore()
    engine = _backend_over(tmp_path, store)

    def unavailable(kind, payload):
        raise OSError("journal cannot be persisted")

    monkeypatch.setattr(engine, "journal", unavailable)
    with pytest.raises(OSError, match="persisted"):
        engine.call("submit", _payload(plan()))
    assert store.jobs == {}


def test_unknown_usage_keeps_every_reservation():
    cap = ImprovementBudget(
        2, 60, diagnostics=2, optimizer_calls=2, target_measurements=2, training_steps=2
    )
    ledger = CampaignLedger(cap)
    ledger.check_and_reserve(plan(budget=cap))
    ledger.settle_usage(cap, JobUsage())
    assert all(value == 0 for value in ledger.snapshot().values())


def test_duplicate_reconciles_after_observation_changes(tmp_path):
    from tests.fixtures.legacy_examples.workflows.fixtures import FixtureObservationSource
    from tests.unit.workflows.improvement.test_review_fixes import observation

    engine = _backend_over(tmp_path, FixtureJobStore())
    submitted = engine.call("submit", _payload(plan()))
    engine._observation_source = FixtureObservationSource(observation(target_version_id="new"))
    assert engine.call("submit", _payload(plan()))["job_id"] == submitted["job_id"]


def test_uncertain_status_keeps_cap_until_actual_usage_is_known(tmp_path):
    class UncertainStore(FixtureJobStore):
        uncertain = True

        def status(self, job_id):
            job = self._resolve(job_id)
            if self.uncertain:
                return replace(job, status="uncertain", error="worker disconnected")
            return replace(
                super().status(job_id),
                usage=JobUsage(improver_calls=1, target_measurements=1, training_steps=4),
            )

    store = UncertainStore()
    cap = ImprovementBudget(1, 60, target_measurements=1, training_steps=8)
    engine = _backend_over(tmp_path, store, budget=cap)
    submitted = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": submitted["job_id"]})
    assert engine.budget_snapshot()["training_steps"] == 6
    recovered = _backend_over(tmp_path, store, budget=cap)
    assert recovered.budget_snapshot() == engine.budget_snapshot()
    store.uncertain = False
    recovered.call("status", {"job_id": submitted["job_id"]})
    assert recovered.budget_snapshot()["training_steps"] == 4
    assert (
        _backend_over(tmp_path, store, budget=cap).budget_snapshot() == recovered.budget_snapshot()
    )


def test_fsync_failure_blocks_dispatch_and_preserves_recovery_cap(tmp_path, monkeypatch):
    import os

    store = FixtureJobStore()
    engine = _backend_over(tmp_path, store)

    def unavailable(descriptor):
        raise OSError("intent fsync failed")

    monkeypatch.setattr(os, "fsync", unavailable)
    with pytest.raises(OSError, match="fsync"):
        engine.call("submit", _payload(plan()))
    assert store.jobs == {}
    assert _backend_over(tmp_path, store).budget_snapshot()["improver_calls"] == 3


@pytest.mark.parametrize("accepted_written", [False, True])
def test_crash_around_acceptance_journal_never_repeats_dispatch(
    tmp_path, monkeypatch, accepted_written
):
    store = FixtureJobStore()
    first = _backend_over(tmp_path, store)
    write = first.journal

    def interrupted(kind, payload):
        if kind == "submission_accepted":
            if accepted_written:
                write(kind, payload)
            raise KeyboardInterrupt("process ended while recording acceptance")
        return write(kind, payload)

    monkeypatch.setattr(first, "journal", interrupted)
    with pytest.raises(KeyboardInterrupt):
        first.call("submit", _payload(plan()))
    recovered = _backend_over(tmp_path, store)
    assert recovered.budget_snapshot()["improver_calls"] == 3
    assert recovered.call("submit", _payload(plan()))["job_id"] in store.jobs
    assert len(store.jobs) == 1

"""Whole-job reservations are durable authority, not execution or cleanup proof."""

import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from threading import Barrier

import pytest

from alphahebe.runs import (
    IdempotencyConflict,
    IntegrityError,
    JobRecord,
    RepositoryError,
    RunRepository,
    UnknownRecordError,
)

IDENTITY = {"package": "alphahebe", "code_digest": "a" * 64, "core": {"version": "1"}}


def reserve(repository, **overrides):
    return repository.reserve_job(
        **{
            "job_id": "job-1",
            "run_id": "campaign",
            "request_digest": "b" * 64,
            "plan_digest": "c" * 64,
            "inputs": {"parent_version_id": "version-1", "configuration": {"x": 0}},
            "implementation": IDENTITY,
            **overrides,
        }
    )


@pytest.fixture
def repository(tmp_path):
    result = RunRepository(tmp_path)
    result.create_run("campaign", {"purpose": "standalone-numeric"})
    return result


def test_additive_migration_preserves_existing_history_and_is_idempotent(repository):
    # Removing the new additive table/metadata reproduces the previous v1 DB
    # layout while retaining actual canonical run/event/idempotency rows.
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute("DROP TABLE jobs")
        connection.execute("DELETE FROM repository_metadata WHERE key = 'jobs_schema'")
        before = {
            table: connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("runs", "lifecycle_events", "idempotency_keys", "repository_metadata")
        }
    restored = RunRepository(repository.root)
    assert restored.get_run("campaign") == repository.get_run("campaign")
    assert restored.list_jobs("campaign") == ()
    RunRepository(repository.root)
    with sqlite3.connect(repository.database_path) as connection:
        for table, rows in before.items():
            query = f"SELECT * FROM {table}"
            if table == "repository_metadata":
                query += " WHERE key != 'jobs_schema'"
            assert connection.execute(query).fetchall() == rows
        assert connection.execute(
            "SELECT value FROM repository_metadata WHERE key = 'jobs_schema'"
        ).fetchone() == ("alphahebe.job.v1",)


def test_future_job_schema_is_refused(repository):
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute(
            "UPDATE repository_metadata SET value = 'future.v9' WHERE key = 'jobs_schema'"
        )
    with pytest.raises(IntegrityError, match="jobs repository schema"):
        RunRepository(repository.root)


def test_one_concurrent_caller_reserves_and_duplicates_cannot_dispatch(repository):
    ready = Barrier(8)

    def submit(_):
        current = RunRepository(repository.root)
        ready.wait(timeout=10)
        return reserve(current)

    with ThreadPoolExecutor(max_workers=8) as pool:
        reservations = list(pool.map(submit, range(8)))
    assert sum(row.created for row in reservations) == 1
    assert len({row.job.sequence for row in reservations}) == 1
    assert len(repository.list_jobs("campaign")) == 1
    assert repository.get_job("job-1").state == "pending"
    # Lost acknowledgement is not proof of a non-start: reopening never mints
    # another initial-dispatch permit, even before a dispatch ID was recorded.
    assert not reserve(RunRepository(repository.root)).created


@pytest.mark.parametrize(
    "change",
    [
        {"inputs": {"configuration": {"x": 1}}},
        {"request_digest": "d" * 64},
        {"job_id": "other-id"},
        {"implementation": {**IDENTITY, "code_digest": "d" * 64}},
    ],
)
def test_conflicting_job_bindings_refuse_without_overwriting(repository, change):
    first = reserve(repository).job
    with pytest.raises(IdempotencyConflict):
        reserve(repository, **change)
    assert repository.get_job("job-1") == first


def test_presentation_digest_is_preserved_and_requests_are_scoped_to_run(repository):
    first = reserve(repository).job
    duplicate = reserve(repository, plan_digest="e" * 64)
    assert duplicate.created is False and duplicate.job == first
    repository.create_run("other-campaign", {})
    assert reserve(repository, job_id="job-2", run_id="other-campaign").created


def test_reservation_failure_cannot_create_an_external_dispatch_permit(repository, monkeypatch):
    before = repository.high_water_mark("campaign")
    original = repository._append_event

    def fail_after_event(*args):
        original(*args)
        raise OSError("database write failed")

    monkeypatch.setattr(repository, "_append_event", fail_after_event)
    with pytest.raises(OSError, match="database write failed"):
        reserve(repository)
    assert repository.list_jobs("campaign") == ()
    assert repository.high_water_mark("campaign") == before


def test_dispatch_requires_original_identity_and_owner(repository):
    first = reserve(repository).job
    with pytest.raises(IntegrityError, match="implementation identity changed"):
        repository.record_job_dispatch("job-1", "owner", implementation={"code": "changed"})
    assert repository.get_job("job-1") == first
    dispatched = repository.record_job_dispatch("job-1", "owner", implementation=IDENTITY)
    assert dispatched.state == "running" and dispatched.dispatch_id == "owner"
    assert repository.record_job_dispatch("job-1", "owner", implementation=IDENTITY) == dispatched
    with pytest.raises(IdempotencyConflict, match="different dispatch owner"):
        repository.record_job_dispatch("job-1", "different", implementation=IDENTITY)
    with pytest.raises(IdempotencyConflict, match="owner does not match"):
        repository.record_job_uncertain("job-1", dispatch_id=None, error="unknown owner")


def test_cancel_intent_never_claims_cleanup_or_grants_a_dispatch(repository):
    reserve(repository)
    cancelling = repository.request_job_cancel("job-1")
    assert cancelling.state == "cancelling" and cancelling.cancel_requested
    assert not cancelling.cleanup_confirmed and not cancelling.receipt
    assert repository.request_job_cancel("job-1") == cancelling
    with pytest.raises(RepositoryError, match="not eligible"):
        repository.record_job_dispatch("job-1", "owner", implementation=IDENTITY)
    uncertain = repository.record_job_uncertain(
        "job-1", dispatch_id=None, error="dispatch acknowledgement unavailable"
    )
    assert uncertain.state == "uncertain" and uncertain.cancel_requested
    assert not reserve(repository).created
    with pytest.raises(ValueError, match="confirmed owned cleanup"):
        repository.finish_job(
            "job-1",
            dispatch_id=None,
            state="cancelled",
            receipt={"reason": "process absent"},
            cleanup_confirmed=False,
        )
    assert repository.get_job("job-1") == uncertain


def test_terminal_receipt_survives_restart_and_conflicting_result_is_refused(repository):
    reserve(repository)
    repository.record_job_dispatch("job-1", "owner", implementation=IDENTITY)
    receipt = {"controller_run_id": "fixed-1", "artifacts": ["v1"], "usage": {"tokens": None}}
    finished = repository.finish_job(
        "job-1", dispatch_id="owner", state="succeeded", receipt=receipt, cleanup_confirmed=True
    )
    reopened = RunRepository(repository.root)
    assert reopened.get_job("job-1") == finished
    assert not reserve(reopened).created
    assert reopened.request_job_cancel("job-1") == finished
    assert (
        reopened.finish_job(
            "job-1", dispatch_id="owner", state="succeeded", receipt=receipt, cleanup_confirmed=True
        )
        == finished
    )
    with pytest.raises(IdempotencyConflict, match="different terminal receipt"):
        reopened.finish_job(
            "job-1",
            dispatch_id="owner",
            state="failed",
            receipt={"error": "different"},
            cleanup_confirmed=True,
            error="different",
        )
    assert reopened.get_job("job-1").receipt["usage"]["tokens"] is None


def test_failed_receipt_transaction_preserves_original_dispatch_for_reconciliation(
    repository, monkeypatch
):
    reserve(repository)
    running = repository.record_job_dispatch("job-1", "owner", implementation=IDENTITY)
    before = repository.high_water_mark("campaign")
    original = repository._append_event

    def crash_after_receipt_event(*args):
        original(*args)
        raise OSError("receipt write failed")

    monkeypatch.setattr(repository, "_append_event", crash_after_receipt_event)
    with pytest.raises(OSError, match="receipt write failed"):
        repository.finish_job(
            "job-1",
            dispatch_id="owner",
            state="failed",
            error="worker failed",
            receipt={"worker_returncode": 1},
            cleanup_confirmed=True,
        )
    assert repository.get_job("job-1") == running
    assert repository.high_water_mark("campaign") == before
    assert not reserve(RunRepository(repository.root)).created


def test_unknown_job_and_tampered_index_are_not_valid_receipts(repository):
    with pytest.raises(UnknownRecordError):
        repository.get_job("missing")
    first = reserve(repository).job
    corrupt = {**asdict(first), "run_id": "different"}
    with sqlite3.connect(repository.database_path) as connection:
        connection.execute("UPDATE jobs SET record_json = ?", (json.dumps(corrupt),))
    with pytest.raises(IntegrityError, match="repository index"):
        repository.get_job(first.job_id)


def test_record_is_frozen_and_never_accepts_success_without_a_dispatch(repository):
    job = reserve(repository).job
    with pytest.raises(TypeError):
        job.inputs["configuration"]["x"] = 2
    with pytest.raises(ValueError, match="require a dispatch identity"):
        replace(job, state="succeeded", receipt={"success": True}, cleanup_confirmed=True)
    assert isinstance(job, JobRecord)


def test_repository_and_job_reader_import_without_campaign_runtime():
    code = """
import importlib.abc, sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('alphahebe.workflows') or fullname.split('.')[0] in {
            'alphadiana', 'alphaapollo', 'torch', 'transformers'
        }:
            raise AssertionError('optional or reverse import: ' + fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.runs import RunRepository, JobRecord
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr

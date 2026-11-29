"""Ownership tests for durable run records and storage."""

from alphahebe.runs import ExecutionReservation, RunRecord, RunRepository
from alphahebe.runs._storage.sqlite import RunRepository as SQLiteRunRepository
from alphahebe.runs.records import ExecutionReservation as RunExecutionReservation
from alphahebe.runs.records import RunRecord as DurableRunRecord
from alphahebe.runs.repository import RunRepository as PublicRunRepository


def test_run_facade_reexports_canonical_owners() -> None:
    assert ExecutionReservation is RunExecutionReservation
    assert RunRecord is DurableRunRecord
    assert RunRepository is PublicRunRepository
    assert RunRepository is SQLiteRunRepository

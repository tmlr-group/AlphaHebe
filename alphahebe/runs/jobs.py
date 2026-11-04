"""Durable whole-job records, independent of campaign and optimizer contracts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from alphahebe._internal.immutable import freeze_mapping

JOB_RECORD_SCHEMA = "alphahebe.job.v1"
TERMINAL_JOB_STATES = frozenset({"succeeded", "failed", "cancelled"})
_STATES = TERMINAL_JOB_STATES | {"pending", "running", "cancelling", "uncertain"}


@dataclass(frozen=True, slots=True)
class JobRecord:
    """One reserved operation and its original dispatch and completion receipt.

    ``inputs`` contains resolved operational inputs, not presentation text.
    A dispatch identity is an opaque owner-issued handle, not a PID or proof
    that a worker started. Only the execution owner can attest cleanup; releasing
    a lock or observing an absent process is not that evidence.
    """

    job_id: str
    run_id: str
    request_digest: str
    plan_digest: str
    inputs: Mapping[str, Any]
    implementation: Mapping[str, Any]
    state: str = "pending"
    dispatch_id: str | None = None
    cancel_requested: bool = False
    receipt: Mapping[str, Any] = field(default_factory=dict)
    cleanup_confirmed: bool = False
    error: str | None = None
    schema_version: str = JOB_RECORD_SCHEMA
    sequence: int | None = None

    def __post_init__(self) -> None:
        for name in ("job_id", "run_id", "schema_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        for name in ("request_digest", "plan_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a 64-character lowercase hex digest")
        if self.state not in _STATES:
            raise ValueError(f"unknown job state {self.state!r}")
        for name in ("dispatch_id", "error"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be non-empty or None")
        for name in ("cancel_requested", "cleanup_confirmed"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("inputs", "implementation", "receipt"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
            object.__setattr__(self, name, freeze_mapping(value))
        if not self.implementation:
            raise ValueError("implementation identity must not be empty")
        if self.state == "pending" and self.dispatch_id is not None:
            raise ValueError("pending jobs have no dispatch identity")
        if self.state in {"running", "succeeded"} and self.dispatch_id is None:
            raise ValueError(f"{self.state} jobs require a dispatch identity")
        if self.state == "cancelling" and not self.cancel_requested:
            raise ValueError("cancelling requires persisted cancellation intent")
        if self.state in {"failed", "uncertain"} and self.error is None:
            raise ValueError(f"{self.state} jobs require an error")
        if self.state in {"pending", "running", "succeeded"} and self.error is not None:
            raise ValueError(f"{self.state} jobs cannot carry an error")
        if self.state in TERMINAL_JOB_STATES:
            if not self.receipt or not self.cleanup_confirmed:
                raise ValueError("terminal jobs require a receipt and confirmed owned cleanup")
        elif self.receipt or self.cleanup_confirmed:
            raise ValueError("nonterminal jobs cannot claim a receipt or completed cleanup")


@dataclass(frozen=True, slots=True)
class JobReservation:
    """Only ``created`` authorizes the caller's initial dispatch attempt."""

    job: JobRecord
    created: bool

    def __post_init__(self) -> None:
        if not isinstance(self.job, JobRecord):
            raise TypeError("job must be a JobRecord")
        if not isinstance(self.created, bool):
            raise TypeError("created must be a bool")

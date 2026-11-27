"""Persist executions collected through AlphaHebe's existing evidence boundary."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict
from typing import Literal

from alphahebe._internal.deadline import Deadline
from alphahebe.artifacts import ArtifactVersion
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.control import EvidenceCollector
from alphahebe.runs import IdempotencyConflict, RepositoryError, RunPersistenceError, RunRepository


class RepositoryEvidenceCollector:
    """Decorate one collector with idempotent execution lifecycle records."""

    def __init__(
        self,
        collector: EvidenceCollector,
        repository: RunRepository,
        *,
        run_id: str,
        authority: Literal["search", "promotion"],
        envelope: Mapping[str, object],
    ) -> None:
        if authority not in {"search", "promotion"}:
            raise ValueError("authority must be search or promotion")
        if authority == "promotion" and envelope.get("promotion_eligible") is False:
            raise ValueError("Development evidence cannot authorize protected promotion")
        self._collector = collector
        self._repository = repository
        self._run_id = run_id
        self._authority = authority
        self._envelope = dict(envelope)
        self._execution_ids: dict[str, str] = {}

    def collect(
        self, version: ArtifactVersion, candidate_id: str, *, timeout_s: float | None = None
    ) -> ExecutionEvidence:
        return self._collect(version, candidate_id, timeout_s=timeout_s)

    def collect_batch(self, version, candidate_id, *, batch, timeout_s=None):
        if self._authority != "search":
            raise ValueError("Batch selection is available only to search")
        if not callable(getattr(self._collector, "collect_batch", None)):
            raise TypeError("Wrapped collector does not support batch execution")
        return self._collect(version, candidate_id, batch=batch, timeout_s=timeout_s)

    def _collect(self, version, candidate_id, *, batch=None, timeout_s=None):
        deadline = Deadline(timeout_s)
        reservation = _persist(
            self._repository.reserve_execution,
            run_id=self._run_id,
            artifact_version_id=version.version_id,
            envelope={
                **self._envelope,
                "authority": self._authority,
                "candidate_id": candidate_id,
                **({"batch": asdict(batch)} if batch is not None else {}),
            },
            idempotency_key=f"{self._authority}:{candidate_id}:execution",
        )
        execution = reservation.execution
        if not reservation.created:
            if execution.status == "pending":
                raise RepositoryError(
                    "execution is already pending; reconcile it explicitly before retrying"
                )
            raise IdempotencyConflict(
                "execution already finished; create an explicit linked replay instead"
            )
        self._execution_ids[candidate_id] = execution.execution_id
        try:
            evidence = (
                self._collector.collect(version, candidate_id, **deadline.kwargs())
                if batch is None
                else self._collector.collect_batch(
                    version, candidate_id, batch=batch, **deadline.kwargs()
                )
            )
            _validate_evidence_identity(evidence, version, candidate_id)
            evidence_ref = _persist(
                self._repository.store_execution_evidence, execution.execution_id, asdict(evidence)
            )
        except BaseException as exc:
            cancelled = not isinstance(exc, Exception)
            _persist(
                self._repository.finish_execution,
                execution.execution_id,
                status="cancelled" if cancelled else "failed",
                error=f"{type(exc).__name__}: execution cancelled"
                if cancelled
                else f"{type(exc).__name__}: {exc}",
            )
            raise
        status = "complete" if evidence.status == "complete" else "failed"
        _persist(
            self._repository.finish_execution,
            execution.execution_id,
            status=status,
            evidence_ref=(evidence_ref if self._authority == "search" else None),
            protected_evidence_ref=(evidence_ref if self._authority == "promotion" else None),
            trajectory_refs=evidence.trajectory_refs,
            cost=asdict(evidence.cost),
            error=(evidence.error if status == "failed" else None),
        )
        return evidence

    def execution_id_for(self, candidate_id: str) -> str:
        try:
            return self._execution_ids[candidate_id]
        except KeyError as exc:
            raise ValueError(f"no execution was collected for {candidate_id!r}") from exc


def _evidence_digest(evidence: ExecutionEvidence) -> str:
    serialized = json.dumps(
        asdict(evidence),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode()).hexdigest()


def _persist(operation, *args, **kwargs):
    """Mark only owned storage failures, never exceptions from a provider call."""
    try:
        return operation(*args, **kwargs)
    except RunPersistenceError:
        raise
    except (OSError, sqlite3.Error) as error:
        raise RunPersistenceError(str(error)) from error


def _validate_evidence_identity(
    evidence: object,
    version: ArtifactVersion,
    candidate_id: str,
) -> None:
    if not isinstance(evidence, ExecutionEvidence):
        raise TypeError("collector must return ExecutionEvidence")
    if evidence.candidate_id != candidate_id:
        raise ValueError(f"collector returned {evidence.candidate_id!r} for {candidate_id!r}")
    if evidence.artifact_digest != version.artifact_digest:
        raise ValueError("execution evidence does not match the requested artifact version")


__all__ = ["RepositoryEvidenceCollector"]

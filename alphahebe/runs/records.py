"""Versioned records for AlphaHebe's durable optimization lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from alphahebe._internal.immutable import freeze_mapping

PROPOSAL_ATTEMPT_SCHEMA = "alphahebe.proposal-attempt.v1"
TRIAL_EXECUTION_SCHEMA = "alphahebe.trial-execution.v1"
PROMOTION_DECISION_SCHEMA = "alphahebe.promotion-decision.v1"
RUN_REPOSITORY_SCHEMA = "alphahebe.run-repository.v1"

ReproductionState = Literal["available", "blocked", "unknown", "not_requested"]


def _freeze_mapping(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    return freeze_mapping(value)


def _require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty")


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One optimization run and its immutable public manifest."""

    run_id: str
    manifest: Mapping[str, Any]
    schema_version: str = RUN_REPOSITORY_SCHEMA
    sequence: int | None = None

    def __post_init__(self) -> None:
        _require_text(self.run_id, "run_id")
        object.__setattr__(self, "manifest", freeze_mapping(self.manifest))


@dataclass(frozen=True, slots=True)
class MethodCheckpointRecord:
    """Auxiliary method state linked to an exact canonical history boundary."""

    run_id: str
    method_id: str
    checkpoint_ref: str
    checkpoint_digest: str
    high_water_mark: int

    def __post_init__(self) -> None:
        for name in ("run_id", "method_id", "checkpoint_ref", "checkpoint_digest"):
            _require_text(getattr(self, name), name)
        if isinstance(self.high_water_mark, bool) or not isinstance(self.high_water_mark, int):
            raise TypeError("high_water_mark must be an integer")
        if self.high_water_mark < 0:
            raise ValueError("high_water_mark must be non-negative")


@dataclass(frozen=True, slots=True)
class ExecutionReservation:
    """Whether this caller atomically created an execution reservation."""

    execution: TrialExecution
    created: bool

    def __post_init__(self) -> None:
        if not isinstance(self.execution, TrialExecution):
            raise TypeError("execution must be a TrialExecution")
        if not isinstance(self.created, bool):
            raise TypeError("created must be a bool")


@dataclass(frozen=True, slots=True)
class ProposalAttempt:
    """One optimizer output, including output that cannot become an artifact."""

    attempt_id: str
    run_id: str
    method_id: str
    status: Literal["proposed", "materialized", "rejected"]
    parent_version_ids: tuple[str, ...]
    proposal: Mapping[str, Any] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)
    rejection_reason: str | None = None
    method_candidate_id: str | None = None
    method_checkpoint_ref: str | None = None
    schema_version: str = PROPOSAL_ATTEMPT_SCHEMA
    sequence: int | None = None

    def __post_init__(self) -> None:
        for name in ("attempt_id", "run_id", "method_id", "schema_version"):
            _require_text(getattr(self, name), name)
        if self.status not in {"proposed", "materialized", "rejected"}:
            raise ValueError(f"unknown proposal status {self.status!r}")
        if any(
            not isinstance(parent, str) or not parent.strip() for parent in self.parent_version_ids
        ):
            raise ValueError("parent_version_ids must contain non-empty strings")
        if len(set(self.parent_version_ids)) != len(self.parent_version_ids):
            raise ValueError("parent_version_ids must not contain duplicates")
        if self.status == "rejected" and not self.rejection_reason:
            raise ValueError("rejected attempts require rejection_reason")
        if self.status != "rejected" and self.rejection_reason is not None:
            raise ValueError("only rejected attempts may have rejection_reason")
        for name in ("method_candidate_id", "method_checkpoint_ref"):
            value = getattr(self, name)
            if value is not None:
                _require_text(value, name)
        object.__setattr__(self, "proposal", _freeze_mapping(self.proposal, "proposal"))
        object.__setattr__(self, "diagnostics", _freeze_mapping(self.diagnostics, "diagnostics"))


@dataclass(frozen=True, slots=True)
class ReproductionStatus:
    """Honest availability of one distinct reproducibility guarantee."""

    state: ReproductionState
    detail: str | None = None

    def __post_init__(self) -> None:
        if self.state not in {"available", "blocked", "unknown", "not_requested"}:
            raise ValueError(f"unknown reproduction state {self.state!r}")
        if self.detail is not None:
            _require_text(self.detail, "detail")


@dataclass(frozen=True, slots=True)
class ReproductionReport:
    """Keep artifact, execution, runtime, and numeric guarantees separate."""

    artifact_rehydration: ReproductionStatus = field(
        default_factory=lambda: ReproductionStatus("available")
    )
    execution_rerun: ReproductionStatus = field(
        default_factory=lambda: ReproductionStatus("unknown")
    )
    runtime_resume: ReproductionStatus = field(
        default_factory=lambda: ReproductionStatus("not_requested")
    )
    numeric_equivalence: ReproductionStatus = field(
        default_factory=lambda: ReproductionStatus("unknown")
    )

    def __post_init__(self) -> None:
        for name in (
            "artifact_rehydration",
            "execution_rerun",
            "runtime_resume",
            "numeric_equivalence",
        ):
            if not isinstance(getattr(self, name), ReproductionStatus):
                raise TypeError(f"{name} must be a ReproductionStatus")


@dataclass(frozen=True, slots=True)
class TrialExecution:
    """Immutable execution of exactly one committed artifact version."""

    execution_id: str
    run_id: str
    artifact_version_id: str
    status: Literal["pending", "complete", "failed", "cancelled", "blocked"]
    envelope: Mapping[str, Any]
    replay_of_execution_id: str | None = None
    evidence_ref: str | None = None
    protected_evidence_ref: str | None = None
    runtime_checkpoint_ref: str | None = None
    trajectory_refs: tuple[str, ...] = ()
    cost: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    reproduction: ReproductionReport = field(default_factory=ReproductionReport)
    schema_version: str = TRIAL_EXECUTION_SCHEMA
    sequence: int | None = None

    def __post_init__(self) -> None:
        for name in ("execution_id", "run_id", "artifact_version_id", "schema_version"):
            _require_text(getattr(self, name), name)
        if self.status not in {"pending", "complete", "failed", "cancelled", "blocked"}:
            raise ValueError(f"unknown execution status {self.status!r}")
        if self.status == "pending" and self.error is not None:
            raise ValueError("pending executions cannot have an error")
        if self.status == "complete" and self.error is not None:
            raise ValueError("complete executions cannot have an error")
        if self.status == "failed" and not self.error:
            raise ValueError("failed executions require an error")
        for name in (
            "replay_of_execution_id",
            "evidence_ref",
            "protected_evidence_ref",
            "runtime_checkpoint_ref",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_text(value, name)
        if any(not isinstance(ref, str) or not ref.strip() for ref in self.trajectory_refs):
            raise ValueError("trajectory_refs must contain non-empty strings")
        object.__setattr__(self, "envelope", _freeze_mapping(self.envelope, "envelope"))
        object.__setattr__(self, "cost", _freeze_mapping(self.cost, "cost"))
        if not isinstance(self.reproduction, ReproductionReport):
            raise TypeError("reproduction must be a ReproductionReport")


@dataclass(frozen=True, slots=True)
class PromotionDecision:
    """Protected retain-or-promote decision over completed executions."""

    decision_id: str
    run_id: str
    incumbent_execution_id: str
    candidate_execution_id: str
    selected_version_id: str
    outcome: Literal["promoted", "retained", "rejected"]
    reason: str
    protected_evidence_ref: str | None = None
    schema_version: str = PROMOTION_DECISION_SCHEMA
    sequence: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "decision_id",
            "run_id",
            "incumbent_execution_id",
            "candidate_execution_id",
            "selected_version_id",
            "reason",
            "schema_version",
        ):
            _require_text(getattr(self, name), name)
        if self.outcome not in {"promoted", "retained", "rejected"}:
            raise ValueError(f"unknown promotion outcome {self.outcome!r}")
        if self.protected_evidence_ref is not None:
            _require_text(self.protected_evidence_ref, "protected_evidence_ref")


__all__ = [
    "PROMOTION_DECISION_SCHEMA",
    "PROPOSAL_ATTEMPT_SCHEMA",
    "TRIAL_EXECUTION_SCHEMA",
    "RUN_REPOSITORY_SCHEMA",
    "ExecutionReservation",
    "MethodCheckpointRecord",
    "PromotionDecision",
    "ProposalAttempt",
    "ReproductionReport",
    "ReproductionState",
    "ReproductionStatus",
    "RunRecord",
    "TrialExecution",
]

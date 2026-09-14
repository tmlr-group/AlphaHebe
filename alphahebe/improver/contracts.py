"""Provider-neutral contracts for the improver loop shared by A and B.

These four records are the minimum agent-facing interface proposed in issue #9:
``Observation`` (what the improver may see), ``MethodCapability`` (what may be
run and why), ``ImprovementPlan`` (what the improver decided) and
``ImprovementJob`` (what actually happened). They stay provider-neutral: Pi,
Diana and Apollo bindings live at integration boundaries and translate their
native records into these contracts.

Boundaries encoded here rather than in tool implementations:

- permitted measurement fields are declared by the observation, and feedback
  measurements in a plan must be among them;
- a method is only ``available`` when every prerequisite is satisfied, and an
  unavailable method must state why;
- improvement actions require a method, fully resolved configuration and a
  validation plan, while investigate/retain/stop stay evidence-only;
- job outcomes distinguish failure, invalid measurement, cancellation and
  valid results without improvement, and an improvement claim requires the
  produced version to have been loaded and measured.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.search.model.training import TrainingCost

IMPROVER_CONTRACT_SCHEMA = "alphahebe.improver-contract.v1"

TARGET_KINDS = frozenset({"model", "harness_config", "harness_source"})
PLAN_ACTIONS = frozenset({"improve_model", "improve_harness", "investigate", "retain", "stop"})
IMPROVE_ACTIONS = frozenset({"improve_model", "improve_harness"})
JOB_STATUSES = frozenset({"pending", "running", "succeeded", "failed", "cancelled", "uncertain"})
JOB_FAILURE_KINDS = frozenset({"execution_error", "invalid_measurement", "cancelled", "uncertain"})
JOB_OUTCOMES = frozenset({"improved", "no_improvement", "inconclusive"})


def _require_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionReference:
    """One referenced execution or report, with its own validity."""

    execution_id: str
    kind: str
    status: str
    error: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.execution_id, "execution_id")
        _require_non_empty(self.kind, "kind")
        if self.status not in {"complete", "failed"}:
            raise ValueError("status must be 'complete' or 'failed'")
        if self.status == "failed" and not self.error:
            raise ValueError("a failed execution reference requires an error")
        if self.error is not None:
            _require_non_empty(self.error, "error")


@dataclass(frozen=True, slots=True)
class TrajectoryReference:
    """Where interaction trajectories live; unavailable stays explicit."""

    location: str
    media_type: str
    available: bool
    detail: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.location, "location")
        _require_non_empty(self.media_type, "media_type")
        if isinstance(self.available, bool) is False:
            raise TypeError("available must be a boolean")
        if not self.available and not self.detail:
            raise ValueError("an unavailable trajectory requires a reason")


@dataclass(frozen=True, slots=True)
class Observation:
    """Optimization-visible view of one run state; missing fields stay missing."""

    run_id: str
    target_version_id: str
    target_kind: str
    valid: bool
    permitted_measurements: tuple[str, ...] = ()
    executions: tuple[ExecutionReference, ...] = ()
    trajectories: tuple[TrajectoryReference, ...] = ()
    errors: tuple[str, ...] = ()
    schema_version: str = IMPROVER_CONTRACT_SCHEMA

    def __post_init__(self) -> None:
        _require_non_empty(self.run_id, "run_id")
        _require_non_empty(self.target_version_id, "target_version_id")
        if self.target_kind not in TARGET_KINDS:
            raise ValueError(f"target_kind must be one of {sorted(TARGET_KINDS)}")
        if not isinstance(self.valid, bool):
            raise TypeError("valid must be a boolean")
        object.__setattr__(self, "permitted_measurements", tuple(self.permitted_measurements))
        for name in self.permitted_measurements:
            _require_non_empty(name, "permitted measurement")
        if len(set(self.permitted_measurements)) != len(self.permitted_measurements):
            raise ValueError("permitted measurements must be unique")
        object.__setattr__(self, "executions", tuple(self.executions))
        object.__setattr__(self, "trajectories", tuple(self.trajectories))
        object.__setattr__(self, "errors", tuple(self.errors))
        for item in self.executions:
            if not isinstance(item, ExecutionReference):
                raise TypeError("executions must contain ExecutionReference records")
        for item in self.trajectories:
            if not isinstance(item, TrajectoryReference):
                raise TypeError("trajectories must contain TrajectoryReference records")
        if not self.valid and not self.errors:
            raise ValueError("an invalid observation must record why")
        for error in self.errors:
            _require_non_empty(error, "observation error")

    def permits(self, measurement: str) -> bool:
        return measurement in self.permitted_measurements


@dataclass(frozen=True, slots=True)
class MethodPrerequisite:
    """One checkable prerequisite; the reason is part of the contract."""

    requirement: str
    satisfied: bool
    detail: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.requirement, "requirement")
        if not isinstance(self.satisfied, bool):
            raise TypeError("satisfied must be a boolean")


@dataclass(frozen=True, slots=True)
class MethodCapability:
    """What one improvement method supports and whether it can run now."""

    method: str
    target_kind: str
    supported_artifacts: frozenset[str]
    available: bool
    prerequisites: tuple[MethodPrerequisite, ...] = ()
    configuration_schema: Mapping[str, object] = field(default_factory=dict)
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.method, "method")
        if self.target_kind not in {"model", "harness"}:
            raise ValueError("capability target_kind must be 'model' or 'harness'")
        object.__setattr__(self, "supported_artifacts", frozenset(self.supported_artifacts))
        if not self.supported_artifacts:
            raise ValueError("a capability must declare its supported artifacts")
        for artifact in self.supported_artifacts:
            _require_non_empty(artifact, "supported artifact")
        object.__setattr__(self, "prerequisites", tuple(self.prerequisites))
        for item in self.prerequisites:
            if not isinstance(item, MethodPrerequisite):
                raise TypeError("prerequisites must contain MethodPrerequisite records")
        if not isinstance(self.available, bool):
            raise TypeError("available must be a boolean")
        object.__setattr__(self, "configuration_schema", freeze_mapping(self.configuration_schema))
        if self.available != all(item.satisfied for item in self.prerequisites):
            raise ValueError("availability must match the declared prerequisites")
        if self.available and self.unavailable_reason is not None:
            raise ValueError("an available method must not carry an unavailable_reason")
        if not self.available:
            _require_non_empty(self.unavailable_reason or "", "unavailable_reason")


@dataclass(frozen=True, slots=True)
class DataReference:
    """Reference to selection masks, sampling plans or datasets bound to a plan."""

    ref: str
    kind: str
    detail: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.ref, "ref")
        _require_non_empty(self.kind, "kind")


@dataclass(frozen=True, slots=True)
class ValidationPlan:
    """How a candidate will be measured; must use optimization-visible fields."""

    measurement: str
    criteria: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.measurement, "measurement")
        object.__setattr__(self, "criteria", freeze_mapping(self.criteria))


@dataclass(frozen=True, slots=True)
class ImprovementBudget:
    """Explicit caps for one improvement job; unknown cost is never zero."""

    improver_calls: int
    wall_seconds: float
    diagnostics: int = 0
    target_measurements: int = 0
    optimizer_calls: int = 0
    training_steps: int | None = None

    def __post_init__(self) -> None:
        for name in ("improver_calls", "diagnostics", "target_measurements", "optimizer_calls"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        value = self.wall_seconds
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("wall_seconds must be finite and positive")
        if self.training_steps is not None and (
            isinstance(self.training_steps, bool)
            or not isinstance(self.training_steps, int)
            or self.training_steps < 1
        ):
            raise ValueError("training_steps must be a positive integer or None")


@dataclass(frozen=True, slots=True)
class ImprovementPlan:
    """One improver decision: improve, investigate, retain or stop."""

    parent_version_id: str
    action: str
    rationale: str
    evidence_refs: tuple[str, ...] = ()
    method: str | None = None
    data_refs: tuple[DataReference, ...] = ()
    configuration: Mapping[str, object] = field(default_factory=dict)
    budget: ImprovementBudget | None = None
    validation: ValidationPlan | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.parent_version_id, "parent_version_id")
        _require_non_empty(self.rationale, "rationale")
        if self.action not in PLAN_ACTIONS:
            raise ValueError(f"action must be one of {sorted(PLAN_ACTIONS)}")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))
        for ref in self.evidence_refs:
            _require_non_empty(ref, "evidence reference")
        if self.action in IMPROVE_ACTIONS:
            _require_non_empty(self.method or "", "method")
            if not self.configuration:
                raise ValueError("improvement requires fully resolved configuration")
            if self.budget is None:
                raise ValueError("improvement requires an explicit budget")
            if self.validation is None:
                raise ValueError("improvement requires a planned validation measurement")
        elif self.method is not None:
            raise ValueError("method is only meaningful for improvement actions")
        object.__setattr__(self, "data_refs", tuple(self.data_refs))
        for item in self.data_refs:
            if not isinstance(item, DataReference):
                raise TypeError("data_refs must contain DataReference records")
        object.__setattr__(self, "configuration", freeze_mapping(self.configuration))
        if self.validation is not None and not isinstance(self.validation, ValidationPlan):
            raise TypeError("validation must be a ValidationPlan")
        if self.budget is not None and not isinstance(self.budget, ImprovementBudget):
            raise TypeError("budget must be an ImprovementBudget")

    @property
    def digest(self) -> str:
        return _canonical_digest(asdict(self))

    def check_against(self, observation: Observation, capability: MethodCapability) -> None:
        """Reject plans that an observation or catalog entry does not support."""
        if not isinstance(observation, Observation):
            raise TypeError("observation must be an Observation")
        if not isinstance(capability, MethodCapability):
            raise TypeError("capability must be a MethodCapability")
        if self.parent_version_id != observation.target_version_id:
            raise ValueError("plan parent differs from the observed target version")
        if self.action not in IMPROVE_ACTIONS:
            raise ValueError("only improvement actions are submitted to methods")
        if not observation.valid:
            raise ValueError("observation is invalid; request investigation or stop instead")
        if self.method != capability.method:
            raise ValueError("plan method differs from the capability entry")
        if not capability.available:
            reason = capability.unavailable_reason or "prerequisites unsatisfied"
            raise ValueError(f"method {capability.method!r} is unavailable: {reason}")
        if self.action == "improve_model" and capability.target_kind != "model":
            raise ValueError("model improvement requires a model-targeted method")
        if self.action == "improve_harness":
            if capability.target_kind != "harness":
                raise ValueError("harness improvement requires a harness-targeted method")
            if observation.target_kind not in {"harness_config", "harness_source"}:
                raise ValueError("harness improvement requires a harness observation")
        assert self.validation is not None
        if not observation.permits(self.validation.measurement):
            raise ValueError(
                f"validation measurement {self.validation.measurement!r} is not "
                "optimization-visible in this observation"
            )


@dataclass(frozen=True, slots=True)
class ImprovementJob:
    """Durable state of one submitted improvement request."""

    job_id: str
    plan_digest: str
    status: str
    effective_version_id: str | None = None
    effective_configuration: Mapping[str, object] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    measurement_refs: tuple[str, ...] = ()
    cost: TrainingCost = field(default_factory=TrainingCost)
    outcome: str | None = None
    validated: bool | None = None
    failure_kind: str | None = None
    error: str | None = None
    schema_version: str = IMPROVER_CONTRACT_SCHEMA

    def __post_init__(self) -> None:
        _require_non_empty(self.job_id, "job_id")
        _require_non_empty(self.plan_digest, "plan_digest")
        if self.status not in JOB_STATUSES:
            raise ValueError(f"status must be one of {sorted(JOB_STATUSES)}")
        object.__setattr__(
            self, "effective_configuration", freeze_mapping(self.effective_configuration)
        )
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        object.__setattr__(self, "measurement_refs", tuple(self.measurement_refs))
        for ref in self.artifacts:
            _require_non_empty(ref, "artifact reference")
        for ref in self.measurement_refs:
            _require_non_empty(ref, "measurement reference")
        if not isinstance(self.cost, TrainingCost):
            raise TypeError("cost must be a TrainingCost")
        if self.status in {"pending", "running"}:
            if self.outcome is not None or self.failure_kind is not None:
                raise ValueError("a live job carries no outcome or failure yet")
        elif self.status == "succeeded":
            if self.outcome not in JOB_OUTCOMES:
                raise ValueError("a succeeded job reports a job outcome")
            if self.failure_kind is not None:
                raise ValueError("a succeeded job carries no failure")
            if self.outcome == "improved":
                if self.validated is not True:
                    raise ValueError(
                        "an improvement claim requires the version to be loaded and measured"
                    )
                if not self.artifacts or not self.measurement_refs:
                    raise ValueError("an improvement claim requires artifacts and measurements")
        elif self.status in {"failed", "cancelled", "uncertain"}:
            if self.failure_kind not in JOB_FAILURE_KINDS:
                raise ValueError(f"a {self.status} job must classify its failure")
            if self.status == "failed" and self.failure_kind != "cancelled" and not self.error:
                raise ValueError("a failed job records its error")
            if self.outcome is not None:
                raise ValueError("a non-succeeded terminal job reports no outcome")


__all__ = [
    "IMPROVER_CONTRACT_SCHEMA",
    "DataReference",
    "ExecutionReference",
    "ImprovementBudget",
    "ImprovementJob",
    "ImprovementPlan",
    "MethodCapability",
    "MethodPrerequisite",
    "Observation",
    "TrajectoryReference",
    "ValidationPlan",
]

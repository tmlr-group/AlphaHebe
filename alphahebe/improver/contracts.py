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
- improvement actions require a method, fully resolved configuration (checked
  against the capability's declared ``required`` keys), an explicit budget and
  a validation plan, while investigate/retain/stop stay evidence-only;
- job status is the one authority for cancellation and uncertain states;
  only ``failed`` carries a ``failure_kind`` (execution error or invalid
  measurement) plus its error, and measured outcomes require the produced
  version to have been loaded and measured.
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
CAPABILITY_TARGET_KINDS = frozenset({"model", "harness"})
PLAN_ACTIONS = frozenset({"improve_model", "improve_harness", "investigate", "retain", "stop"})
IMPROVE_ACTIONS = frozenset({"improve_model", "improve_harness"})
JOB_STATUSES = frozenset({"pending", "running", "succeeded", "failed", "cancelled", "uncertain"})
JOB_FAILURE_KINDS = frozenset({"execution_error", "invalid_measurement"})
JOB_OUTCOMES = frozenset({"improved", "no_improvement", "inconclusive"})
MEASURED_OUTCOMES = frozenset({"improved", "no_improvement"})


def _require_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_sequence(value, name: str) -> tuple:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of items, not a string")
    return tuple(value)


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=sorted,
        ).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionReference:
    """One referenced execution or report, with its own validity.

    Cancelled and blocked executions surface through ``Observation.errors``;
    a referenced execution is terminal and complete, failed or cancelled.
    """

    execution_id: str
    kind: str
    status: str
    error: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.execution_id, "execution_id")
        _require_non_empty(self.kind, "kind")
        if self.status not in {"complete", "failed", "cancelled"}:
            raise ValueError("status must be 'complete', 'failed' or 'cancelled'")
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
        if not isinstance(self.available, bool):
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
        _require_non_empty(self.schema_version, "schema_version")
        if self.target_kind not in TARGET_KINDS:
            raise ValueError(f"target_kind must be one of {sorted(TARGET_KINDS)}")
        if not isinstance(self.valid, bool):
            raise TypeError("valid must be a boolean")
        measurements = _require_sequence(self.permitted_measurements, "permitted_measurements")
        for name in measurements:
            _require_non_empty(name, "permitted measurement")
        if len(set(measurements)) != len(measurements):
            raise ValueError("permitted measurements must be unique")
        object.__setattr__(self, "permitted_measurements", measurements)
        executions = _require_sequence(self.executions, "executions")
        for item in executions:
            if not isinstance(item, ExecutionReference):
                raise TypeError("executions must contain ExecutionReference records")
        object.__setattr__(self, "executions", executions)
        trajectories = _require_sequence(self.trajectories, "trajectories")
        for item in trajectories:
            if not isinstance(item, TrajectoryReference):
                raise TypeError("trajectories must contain TrajectoryReference records")
        object.__setattr__(self, "trajectories", trajectories)
        errors = _require_sequence(self.errors, "errors")
        for error in errors:
            _require_non_empty(error, "observation error")
        object.__setattr__(self, "errors", errors)
        if not self.valid and not errors:
            raise ValueError("an invalid observation must record why")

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
    """What one improvement method supports and whether it can run now.

    ``configuration_schema`` is a JSON-schema fragment describing a valid plan
    configuration for this method. Its ``required`` key list is enforced when a
    plan is submitted; deeper schema validation stays executor-side.
    """

    method: str
    target_kind: str
    supported_artifacts: frozenset[str]
    available: bool
    prerequisites: tuple[MethodPrerequisite, ...] = ()
    configuration_schema: Mapping[str, object] = field(default_factory=dict)
    unavailable_reason: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.method, "method")
        if self.target_kind not in CAPABILITY_TARGET_KINDS:
            raise ValueError(
                f"capability target_kind must be one of {sorted(CAPABILITY_TARGET_KINDS)}"
            )
        artifacts = self.supported_artifacts
        if isinstance(artifacts, (str, bytes)):
            raise TypeError("supported_artifacts must be a set of items, not a string")
        for artifact in artifacts:
            _require_non_empty(artifact, "supported artifact")
        object.__setattr__(self, "supported_artifacts", frozenset(artifacts))
        if not self.supported_artifacts:
            raise ValueError("a capability must declare its supported artifacts")
        prerequisites = _require_sequence(self.prerequisites, "prerequisites")
        for item in prerequisites:
            if not isinstance(item, MethodPrerequisite):
                raise TypeError("prerequisites must contain MethodPrerequisite records")
        object.__setattr__(self, "prerequisites", prerequisites)
        if not isinstance(self.available, bool):
            raise TypeError("available must be a boolean")
        object.__setattr__(self, "configuration_schema", freeze_mapping(self.configuration_schema))
        if self.available != all(item.satisfied for item in self.prerequisites):
            raise ValueError("availability must match the declared prerequisites")
        if self.available and self.unavailable_reason is not None:
            raise ValueError("an available method must not carry an unavailable_reason")
        if not self.available:
            _require_non_empty(self.unavailable_reason or "", "unavailable_reason")

    def required_configuration_keys(self) -> tuple[str, ...]:
        """The plan-configuration keys this capability requires at submission."""

        required = self.configuration_schema.get("required")
        if isinstance(required, (list, tuple)) and all(
            isinstance(key, str) and key.strip() for key in required
        ):
            return tuple(required)
        return ()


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
    """Explicit caps for one improvement job; unknown cost is never zero.

    A cap of zero forbids that activity; ``check_against`` refuses improvement
    submissions whose own improver call is not covered by the budget.
    """

    improver_calls: int
    wall_seconds: float
    diagnostics: int = 0
    target_measurements: int = 0
    optimizer_calls: int = 0
    training_steps: int | None = None

    def __post_init__(self) -> None:
        for name in ("improver_calls", "diagnostics", "target_measurements", "optimizer_calls"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        value = self.wall_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("wall_seconds must be numeric")
        if not math.isfinite(value) or value <= 0:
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
        evidence_refs = _require_sequence(self.evidence_refs, "evidence_refs")
        for ref in evidence_refs:
            _require_non_empty(ref, "evidence reference")
        object.__setattr__(self, "evidence_refs", evidence_refs)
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
        data_refs = _require_sequence(self.data_refs, "data_refs")
        for item in data_refs:
            if not isinstance(item, DataReference):
                raise TypeError("data_refs must contain DataReference records")
        object.__setattr__(self, "data_refs", data_refs)
        object.__setattr__(self, "configuration", freeze_mapping(self.configuration))
        if self.validation is not None and not isinstance(self.validation, ValidationPlan):
            raise TypeError("validation must be a ValidationPlan")
        if self.budget is not None and not isinstance(self.budget, ImprovementBudget):
            raise TypeError("budget must be an ImprovementBudget")
        try:
            _canonical_digest(asdict(self))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"plan values must be canonically encodable: {exc}") from exc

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
        if self.action == "improve_model":
            if capability.target_kind != "model":
                raise ValueError("model improvement requires a model-targeted method")
            if observation.target_kind != "model":
                raise ValueError("model improvement requires a model observation")
        if self.action == "improve_harness":
            if capability.target_kind != "harness":
                raise ValueError("harness improvement requires a harness-targeted method")
            if observation.target_kind not in {"harness_config", "harness_source"}:
                raise ValueError("harness improvement requires a harness observation")
        assert self.budget is not None and self.validation is not None
        if self.budget.improver_calls < 1:
            raise ValueError("the submitted improvement is not covered by the plan budget")
        missing = [
            key for key in capability.required_configuration_keys() if key not in self.configuration
        ]
        if missing:
            raise ValueError(f"configuration misses schema-required keys: {sorted(missing)}")
        if not observation.permits(self.validation.measurement):
            raise ValueError(
                f"validation measurement {self.validation.measurement!r} is not "
                "optimization-visible in this observation"
            )


@dataclass(frozen=True, slots=True)
class ImprovementJob:
    """Durable state of one submitted improvement request.

    ``status`` is the single authority for cancellation and uncertain states:
    they carry no ``failure_kind``. Only a ``failed`` job classifies its failure
    as ``execution_error`` or ``invalid_measurement`` with a recorded error.
    ``cost`` covers target sampling and measurement for this job; None means
    not measured, and optimizer-internal passes stay the optimizer's accounting.
    """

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
        _require_non_empty(self.schema_version, "schema_version")
        if self.status not in JOB_STATUSES:
            raise ValueError(f"status must be one of {sorted(JOB_STATUSES)}")
        object.__setattr__(
            self, "effective_configuration", freeze_mapping(self.effective_configuration)
        )
        artifacts = _require_sequence(self.artifacts, "artifacts")
        for ref in artifacts:
            _require_non_empty(ref, "artifact reference")
        object.__setattr__(self, "artifacts", artifacts)
        measurement_refs = _require_sequence(self.measurement_refs, "measurement_refs")
        for ref in measurement_refs:
            _require_non_empty(ref, "measurement reference")
        object.__setattr__(self, "measurement_refs", measurement_refs)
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
            if self.outcome in MEASURED_OUTCOMES:
                if self.validated is not True:
                    raise ValueError(
                        "a measured outcome requires the version to be loaded and measured"
                    )
                if not self.effective_version_id:
                    raise ValueError("a measured outcome names its effective version")
                if not self.artifacts or not self.measurement_refs:
                    raise ValueError("a measured outcome requires artifacts and measurements")
        else:
            if self.outcome is not None:
                raise ValueError("a non-succeeded terminal job reports no outcome")
            if self.status == "failed":
                if self.failure_kind not in JOB_FAILURE_KINDS:
                    raise ValueError(
                        "a failed job classifies execution_error or invalid_measurement"
                    )
                if not self.error:
                    raise ValueError("a failed job records its error")
            elif self.failure_kind is not None:
                raise ValueError(f"a {self.status} job is classified by its status alone")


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

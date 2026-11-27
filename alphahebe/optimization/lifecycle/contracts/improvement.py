"""Provider-neutral contracts for the improver loop shared by A and B.

These four records are the minimum agent-facing interface proposed in issue #9:
``Observation`` (what the improver may see), ``MethodCapability`` (what may be
run and why), ``ImprovementPlan`` (what the improver decided) and
``ImprovementJob`` (what actually happened). They stay provider-neutral: Pi,
Diana and Apollo bindings live at integration boundaries and translate their
native records into these contracts.

Boundaries encoded here rather than in tool implementations:

- permitted measurement fields are declared by the observation (bound to the
  run's evaluation manifest before execution and stable for one run), and a
  plan's validation measurement must be among them;
- a method is only ``available`` when every prerequisite is satisfied, and an
  unavailable method must state why;
- improvement actions require a method, fully resolved configuration (checked
  against the capability's declared ``required`` keys, whose declaration is
  itself validated), an explicit budget covering the improver call, the
  mandatory validation measurement and any configured ``total_steps``, and a
  validation plan; investigate/retain/stop stay evidence-only;
- ``ImprovementPlan.request_digest`` is the stable submission identity used
  for duplicate prevention and restart reconciliation, while ``digest``
  identifies the full decision record;
- job status is the one authority for cancellation and uncertain states;
  only ``failed`` carries a ``failure_kind`` (execution error or invalid
  measurement) plus its error, and measured outcomes require the produced
  version to have been loaded and measured and their consumed usage recorded.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.optimization.lifecycle.contracts.training import TrainingCost

IMPROVER_CONTRACT_SCHEMA = "alphahebe.improver-contract.v1"

#: Observation target kinds. ``model`` maps to model artifacts;
#: ``harness_source`` to ``artifact_kind == "source"`` trees and
#: ``harness_config`` to serialized/native configuration artifacts
#: (including committed ``workflow`` configs and ``prompt`` artifacts). The
#: observation adapter (B) applies this mapping; no other classification
#: authority exists.
HARNESS_TARGET_KINDS = frozenset({"harness_config", "harness_source"})
TARGET_KINDS = frozenset({"model", *HARNESS_TARGET_KINDS})
CAPABILITY_TARGET_KINDS = frozenset({"model", "harness"})
EXECUTION_KINDS = frozenset({"search", "promotion", "training", "measurement", "diagnostic"})
PLAN_ACTIONS = frozenset({"improve_model", "improve_harness", "investigate", "retain", "stop"})
IMPROVE_ACTIONS = frozenset({"improve_model", "improve_harness"})
JOB_STATUSES = frozenset(
    {"pending", "running", "cancelling", "succeeded", "failed", "cancelled", "uncertain"}
)
LIVE_JOB_STATUSES = frozenset({"pending", "running", "cancelling"})
JOB_FAILURE_KINDS = frozenset({"execution_error", "invalid_measurement"})
JOB_OUTCOMES = frozenset({"improved", "no_improvement", "inconclusive"})
MEASURED_OUTCOMES = frozenset({"improved", "no_improvement"})

_PLAN_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


def _require_non_empty(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _require_sequence(value, name: str) -> tuple:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of items, not a string")
    return tuple(value)


def _canonical(value: object):
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"{type(value).__name__} is not canonically encodable")


def _canonical_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=_canonical,
        ).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class ExecutionReference:
    """One referenced execution or report, with its own state.

    ``pending`` and ``blocked`` references carry the execution identity a
    restart must reconcile before resubmitting; ``failed`` requires its error.
    """

    execution_id: str
    kind: str
    status: str
    error: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty(self.execution_id, "execution_id")
        if self.kind not in EXECUTION_KINDS:
            raise ValueError(f"kind must be one of {sorted(EXECUTION_KINDS)}")
        if self.status not in {"complete", "failed", "cancelled", "pending", "blocked"}:
            raise ValueError(
                "status must be 'complete', 'failed', 'cancelled', 'pending' or 'blocked'"
            )
        if self.status == "failed" and not self.error:
            raise ValueError("a failed execution reference requires an error")
        if self.error is not None:
            _require_non_empty(self.error, "error")


@dataclass(frozen=True, slots=True)
class TrajectoryReference:
    """Where interaction trajectories live; unavailable stays explicit.

    Diana trajectory blobs use ``application/jsonl`` by convention.
    """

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
    """Optimization-visible view of one run state; missing fields stay missing.

    One observation presents one target view of the underlying target agent.
    Before choosing the repair target, the improver requests the paired
    observations of the same run — the model view and the harness view share
    ``run_id`` and the target-agent linkage while each binds its own
    ``target_kind`` and version — and submits against exactly one of them;
    B's adapter exposes both views per run rather than preselecting a side.

    ``permitted_measurements`` names the optimization-visible measurement
    fields declared before execution (held-out and final-audit fields stay
    out); the names are bound to the run's evaluation manifest and stable
    across observations of one run — the adapter derives them from the
    declaring evaluation's benchmark/scorer identity. Model-target
    observations additionally require a declared non-protected
    dev-measurement evaluation: today's model flow only records protected
    promotion evaluations, so B's adapter must add that producer before
    ``improve_model`` plans can pass the submission boundary. ``measured``
    carries the current values of any subset of those fields; a missing field
    was not measured, not zero.
    """

    run_id: str
    target_version_id: str
    target_kind: str
    valid: bool
    permitted_measurements: tuple[str, ...] = ()
    measured: Mapping[str, float] = field(default_factory=dict)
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
        measured = freeze_mapping(self.measured)
        for name, value in measured.items():
            if name not in measurements:
                raise ValueError(f"measured field {name!r} is not optimization-visible")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"measured field {name!r} must be numeric")
            if not math.isfinite(value):
                raise ValueError(f"measured field {name!r} must be finite")
        object.__setattr__(self, "measured", measured)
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
    configuration for this method; its ``required`` key list (a list of
    non-empty strings) is enforced when a plan is submitted, and a malformed
    declaration is rejected here rather than silently disabling the check.
    Deeper schema validation stays executor-side. ``supported_artifacts`` is
    checked by B's executor when binding produced artifacts to a job.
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
        required = self.configuration_schema.get("required")
        if required is not None:
            if not isinstance(required, (list, tuple)) or not all(
                isinstance(key, str) and key.strip() for key in required
            ):
                raise ValueError(
                    "configuration_schema 'required' must be a list of non-empty strings"
                )
        if self.available != all(item.satisfied for item in self.prerequisites):
            raise ValueError("availability must match the declared prerequisites")
        if self.available and self.unavailable_reason is not None:
            raise ValueError("an available method must not carry an unavailable_reason")
        if not self.available:
            _require_non_empty(self.unavailable_reason or "", "unavailable_reason")

    def required_configuration_keys(self) -> tuple[str, ...]:
        """The plan-configuration keys this capability requires at submission."""

        required = self.configuration_schema.get("required")
        return tuple(required) if required is not None else ()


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

    A cap of zero forbids that activity. ``training_steps`` of ``None`` leaves
    training uncapped, but a plan whose configuration declares ``total_steps``
    must cap them (``check_against`` refuses the combination); methods naming
    their step key differently, and optimizer-call coverage for harness
    methods, are validated executor-side. An ImproverCampaign binds a durable
    wall deadline, propagates it to supported runtimes and refuses new work
    that cannot fit. Job executors own their declared job wall-time cap;
    status, cancellation and cleanup remain available after expiry.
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
            or self.training_steps < 0
        ):
            raise ValueError("training_steps must be a non-negative integer or None")


@dataclass(frozen=True, slots=True)
class ImprovementPlan:
    """One improver decision: improve, investigate, retain or stop.

    ``digest`` identifies the full decision record. ``request_digest`` is the
    stable submission identity: it ignores only presentation (rationale text,
    evidence ordering, reference detail) so a regenerated plan after restart
    reconciles with the original request instead of duplicating it. It covers
    the budget and validation criteria, so an operationally different attempt
    — an extended deadline, more measurements, changed acceptance criteria —
    is a new request, while an identical payload replayed after a terminal
    outcome reconciles to the existing job; a store records further attempts
    of the same payload as its own policy under the same request identity.
    Evidence-only decisions are the durable decision records of a campaign;
    the improver persists them in the run history. ``evidence_refs`` must
    resolve to records the observation or the run store exposes; B's job
    store validates that resolution when binding a submission.
    """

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
        else:
            if self.method is not None:
                raise ValueError("method is only meaningful for improvement actions")
            if self.budget is not None or self.validation is not None:
                raise ValueError("investigate, retain and stop stay evidence-only")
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

    @property
    def request_digest(self) -> str:
        return _canonical_digest(
            {
                "action": self.action,
                "method": self.method,
                "parent_version_id": self.parent_version_id,
                "configuration": dict(self.configuration),
                "data_refs": sorted((item.ref, item.kind) for item in self.data_refs),
                "measurement": self.validation.measurement if self.validation else None,
                "budget": asdict(self.budget) if self.budget is not None else None,
                "criteria": dict(self.validation.criteria) if self.validation else None,
            }
        )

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
            if observation.target_kind not in HARNESS_TARGET_KINDS:
                raise ValueError("harness improvement requires a harness observation")
        assert self.budget is not None and self.validation is not None
        if self.budget.improver_calls < 1:
            raise ValueError("the submitted improvement is not covered by the plan budget")
        if self.budget.target_measurements < 1:
            raise ValueError("the mandatory validation measurement is not covered by the budget")
        missing = [
            key for key in capability.required_configuration_keys() if key not in self.configuration
        ]
        if missing:
            raise ValueError(f"configuration misses schema-required keys: {sorted(missing)}")
        configured_steps = self.configuration.get("total_steps")
        if configured_steps is not None or "total_steps" in self.configuration:
            if (
                isinstance(configured_steps, bool)
                or not isinstance(configured_steps, int)
                or configured_steps < 1
            ):
                raise ValueError("configured total_steps must be a positive integer")
            if self.budget.training_steps is None:
                raise ValueError("a plan that configures training steps must cap them")
            if self.budget.training_steps < configured_steps:
                raise ValueError("the training-step cap does not cover the configured steps")
        if not observation.permits(self.validation.measurement):
            raise ValueError(
                f"validation measurement {self.validation.measurement!r} is not "
                "optimization-visible in this observation"
            )


@dataclass(frozen=True, slots=True)
class JobUsage:
    """Measured usage per budget category; ``None`` means not measured.

    Adapters converting zero-defaulted upstream costs must pass ``None`` for
    categories the source did not measure rather than a measured zero.
    """

    improver_calls: int | None = None
    diagnostics: int | None = None
    target_measurements: int | None = None
    optimizer_calls: int | None = None
    training_steps: int | None = None
    wall_seconds: float | None = None

    def __post_init__(self) -> None:
        for name in (
            "improver_calls",
            "diagnostics",
            "target_measurements",
            "optimizer_calls",
            "training_steps",
        ):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{name} must be an integer or None")
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative or None")
        value = self.wall_seconds
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("wall_seconds must be finite and non-negative or None")


@dataclass(frozen=True, slots=True)
class ImprovementJob:
    """Durable state of one submitted improvement request.

    Every job record is a submitted request: ``run_id`` and ``request_digest``
    are required reconciliation linkage (the composite key job stores
    deduplicate and recover on), so a jobs-only store can rebuild the key
    without the plan record; unsent drafts are not job records. Optionally
    build them with :meth:`from_plan`. ``submitted_at`` is an ISO 8601
    timestamp. ``status`` is the single authority for cancellation and
    uncertain states: ``cancelling`` records a requested-but-unconfirmed
    cancellation, and an ``uncertain`` job records why contact was lost in
    ``error``. Only a ``failed`` job classifies its failure as
    ``execution_error`` or ``invalid_measurement``. ``cost`` aggregates target
    sampling plus validation-measurement token usage (``None`` means not
    measured; optimizer-internal passes stay the optimizer's own accounting),
    while ``usage.wall_seconds`` is the authority for budget-relevant wall
    time.
    """

    job_id: str
    plan_digest: str
    status: str
    run_id: str
    request_digest: str
    effective_version_id: str | None = None
    effective_configuration: Mapping[str, object] = field(default_factory=dict)
    artifacts: tuple[str, ...] = ()
    measurement_refs: tuple[str, ...] = ()
    cost: TrainingCost = field(default_factory=TrainingCost)
    usage: JobUsage = field(default_factory=JobUsage)
    outcome: str | None = None
    validated: bool | None = None
    failure_kind: str | None = None
    error: str | None = None
    submitted_at: str | None = None
    schema_version: str = IMPROVER_CONTRACT_SCHEMA

    def __post_init__(self) -> None:
        _require_non_empty(self.job_id, "job_id")
        if not isinstance(self.plan_digest, str) or not _PLAN_DIGEST_PATTERN.fullmatch(
            self.plan_digest
        ):
            raise ValueError("plan_digest must be a 64-character lowercase hex digest")
        _require_non_empty(self.run_id, "run_id")
        if not isinstance(self.request_digest, str) or not _PLAN_DIGEST_PATTERN.fullmatch(
            self.request_digest
        ):
            raise ValueError(
                "request_digest is required linkage and must be a 64-character lowercase hex digest"
            )
        _require_non_empty(self.schema_version, "schema_version")
        if self.status not in JOB_STATUSES:
            raise ValueError(f"status must be one of {sorted(JOB_STATUSES)}")
        if self.validated is not None and not isinstance(self.validated, bool):
            raise TypeError("validated must be a boolean or None")
        if self.error is not None:
            _require_non_empty(self.error, "error")
        if self.effective_version_id is not None:
            _require_non_empty(self.effective_version_id, "effective_version_id")
        if self.submitted_at is not None:
            _require_non_empty(self.submitted_at, "submitted_at")
            candidate = (
                self.submitted_at[:-1] + "+00:00" if self.submitted_at.endswith("Z") else None
            )
            try:
                datetime.fromisoformat(candidate or self.submitted_at)
            except ValueError as exc:
                raise ValueError("submitted_at must be an ISO 8601 timestamp") from exc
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
        if not isinstance(self.usage, JobUsage):
            raise TypeError("usage must be a JobUsage")
        if self.status in LIVE_JOB_STATUSES:
            if self.outcome is not None or self.failure_kind is not None:
                raise ValueError("a live job carries no outcome or failure yet")
        elif self.status == "succeeded":
            if self.outcome not in JOB_OUTCOMES:
                raise ValueError("a succeeded job reports a job outcome")
            if self.failure_kind is not None:
                raise ValueError("a succeeded job carries no failure")
            if self.error is not None:
                raise ValueError("a succeeded job carries no error")
            if self.outcome in MEASURED_OUTCOMES:
                if self.validated is not True:
                    raise ValueError(
                        "a measured outcome requires the version to be loaded and measured"
                    )
                if not self.effective_version_id:
                    raise ValueError("a measured outcome names its effective version")
                if not self.artifacts or not self.measurement_refs:
                    raise ValueError("a measured outcome requires artifacts and measurements")
                if not self.usage.improver_calls or not self.usage.target_measurements:
                    raise ValueError("a measured outcome records the usage it actually consumed")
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
            elif self.status == "uncertain":
                if not self.error:
                    raise ValueError("an uncertain job records why contact was lost")
                if self.failure_kind is not None:
                    raise ValueError("an uncertain job is classified by its status alone")
            elif self.failure_kind is not None:
                raise ValueError(f"a {self.status} job is classified by its status alone")

    @classmethod
    def from_plan(
        cls,
        job_id: str,
        plan: ImprovementPlan,
        run_id: str,
        status: str = "pending",
        **overrides: object,
    ) -> ImprovementJob:
        """Build the initial durable record for a plan submission.

        Every submitted job carries its reconciliation linkage by
        construction; pre-submission drafts never become job records.
        """

        fields: dict[str, object] = {
            "job_id": job_id,
            "plan_digest": plan.digest,
            "status": status,
            "run_id": run_id,
            "request_digest": plan.request_digest,
            "effective_configuration": dict(plan.configuration),
        }
        fields.update(overrides)
        return cls(**fields)


@dataclass(frozen=True, slots=True)
class DiagnosticRequest:
    """One bounded diagnostic operation, separate from improvement plans.

    ``investigate`` decisions record that diagnosis is wanted; this record is
    the typed request that actually executes it: a named operation the
    observation adapter supports (for example ``rerun_measurement`` or
    ``inspect_configuration``) with explicit parameters and its own budget.
    Diagnostics never train anything and produce new observations, not
    outcomes.
    """

    operation: str
    parent_version_id: str
    budget: ImprovementBudget
    parameters: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty(self.operation, "operation")
        _require_non_empty(self.parent_version_id, "parent_version_id")
        if not isinstance(self.budget, ImprovementBudget):
            raise TypeError("budget must be an ImprovementBudget")
        object.__setattr__(self, "parameters", freeze_mapping(self.parameters))
        if self.budget.diagnostics < 1:
            raise ValueError("a diagnostic request requires diagnostics budget")

    @property
    def request_digest(self) -> str:
        return _canonical_digest(
            {
                "operation": self.operation,
                "parent_version_id": self.parent_version_id,
                "parameters": dict(self.parameters),
                "budget": asdict(self.budget),
            }
        )


__all__ = [
    "CAPABILITY_TARGET_KINDS",
    "EXECUTION_KINDS",
    "HARNESS_TARGET_KINDS",
    "IMPROVER_CONTRACT_SCHEMA",
    "IMPROVE_ACTIONS",
    "JOB_FAILURE_KINDS",
    "JOB_OUTCOMES",
    "JOB_STATUSES",
    "LIVE_JOB_STATUSES",
    "MEASURED_OUTCOMES",
    "PLAN_ACTIONS",
    "TARGET_KINDS",
    "DataReference",
    "DiagnosticRequest",
    "ExecutionReference",
    "ImprovementBudget",
    "ImprovementJob",
    "ImprovementPlan",
    "JobUsage",
    "MethodCapability",
    "MethodPrerequisite",
    "Observation",
    "TrajectoryReference",
    "ValidationPlan",
]

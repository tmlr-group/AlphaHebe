"""Projection of a measurement verdict onto the #10 improver observation.

The projection is deliberately narrow.  It publishes the request-bound solver
trajectory reference, the measurement execution state, and a caller-declared
development metric.  It never publishes ``JudgmentResult.trace_ref``: that path
can contain the judge's frozen instructions and private provider trace.
Calibration and hold-out verdicts stay on the evaluation side and are rejected
before an ``Observation`` can be built.

Content-addressed solver references are retained for a future resolver but are
marked unavailable here.  This adapter has no resolver and does not infer
provenance or availability from a URI scheme.

The measurement provider and its contracts belong to Diana. This concrete
Hebe adapter loads the improver observation contract only when projecting a
development result; importing ordinary Hebe search does not load Diana.
"""

from __future__ import annotations

from alphadiana.measurement.contracts import (
    MEASUREMENT_SCOPES,
    JudgmentRequest,
    JudgmentResult,
    MeasurementContractError,
    ProtectedMeasurementError,
)


def _improver_contracts() -> tuple[type, type, type]:
    """Load #10 contracts only at the integration boundary."""

    try:
        from alphahebe.optimization.control.improvement.contracts import (
            ExecutionReference,
            Observation,
            TrajectoryReference,
        )
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("alphahebe.optimization.control.improvement"):
            raise
        raise MeasurementContractError(
            "Observation projection requires the shared #10 improver contracts; "
            "install or merge alphahebe.optimization.control.improvement before projecting"
        ) from exc
    return Observation, ExecutionReference, TrajectoryReference


def project_observation(
    request: JudgmentRequest,
    result: JudgmentResult,
    *,
    run_id: str,
    target_version_id: str,
    execution_id: str,
    target_kind: str = "model",
    scope: str | None = None,
    measurement_name: str | None = None,
    trajectory_media_type: str = "application/json",
) -> object:
    """Map one development judgment onto #10's ``Observation``.

    ``measurement_name`` is mandatory for a value to enter ``measured``.  A
    valid ``correct`` verdict becomes ``1.0`` and ``incorrect`` becomes
    ``0.0``.  Invalid results carry no measured value and instead make the
    observation invalid with an error.  This distinction prevents provider or
    protocol failures from being treated as incorrect solver answers.

    The request carries an immutable scope declaration.  A caller may repeat
    that declaration with ``scope`` as an assertion, but cannot relabel it.
    Calibration and hold-out item-level correctness are protected evidence;
    those requests raise :class:`ProtectedMeasurementError` and produce no
    improver record.
    """

    if not isinstance(request, JudgmentRequest):
        raise TypeError("request must be a JudgmentRequest")
    if not isinstance(result, JudgmentResult):
        raise TypeError("result must be a JudgmentResult")
    if result.sample_id != request.sample_id:
        raise ValueError("judgment result does not bind the request sample")
    identity = result.judge_identity
    if (
        identity.dataset_revision != request.dataset_revision
        or identity.item_id != request.item_id
        or identity.solver_record_digest != request.solver_record_digest
    ):
        raise ValueError("judgment identity does not bind the request")
    if result.execution_id is None or result.execution_id != execution_id:
        raise ValueError("judgment result does not bind the measurement execution")
    request_scope = request.scope
    if request_scope not in MEASUREMENT_SCOPES:
        raise ValueError(f"scope must be one of {sorted(MEASUREMENT_SCOPES)}")
    if scope is not None:
        if scope not in MEASUREMENT_SCOPES:
            raise ValueError(f"scope must be one of {sorted(MEASUREMENT_SCOPES)}")
        if scope != request_scope:
            raise ValueError("scope cannot relabel the request's immutable scope")
    if request_scope != "development":
        raise ProtectedMeasurementError(
            f"{request_scope} judgment results are protected and cannot produce "
            "an improver Observation"
        )
    for name, value in (
        ("run_id", run_id),
        ("target_version_id", target_version_id),
        ("execution_id", execution_id),
        ("target_kind", target_kind),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if measurement_name is not None and (
        not isinstance(measurement_name, str) or not measurement_name.strip()
    ):
        raise ValueError("measurement_name must be non-empty when supplied")
    if not isinstance(trajectory_media_type, str) or not trajectory_media_type.strip():
        raise ValueError("trajectory_media_type must be non-empty")

    Observation, ExecutionReference, TrajectoryReference = _improver_contracts()
    execution_status = "complete" if result.valid else "failed"
    execution_error = None if result.valid else _invalid_error(result)
    execution = ExecutionReference(
        execution_id=execution_id,
        kind="measurement",
        status=execution_status,
        error=execution_error,
    )

    trajectory_ref = request.solver_trajectory_ref
    if trajectory_ref:
        trajectory = TrajectoryReference(
            location=trajectory_ref,
            media_type=trajectory_media_type,
            available=False,
            detail=(
                "solver trajectory reference is content-addressed but no trusted "
                "resolver is configured"
            ),
        )
    else:
        trajectory = TrajectoryReference(
            location=f"inline://solver/{request.sample_id}",
            media_type=trajectory_media_type,
            available=False,
            detail=(
                "solver trajectory is inline in the request and has no persisted resolver"
                if request.solver_trajectory
                else "solver trajectory was unavailable"
            ),
        )

    measured: dict[str, float] = {}
    if result.valid and measurement_name is not None:
        measured[measurement_name] = 1.0 if result.verdict == "correct" else 0.0
    errors = () if result.valid else (_invalid_error(result),)
    return Observation(
        run_id=run_id,
        target_version_id=target_version_id,
        target_kind=target_kind,
        valid=result.valid,
        permitted_measurements=(measurement_name,) if measurement_name is not None else (),
        measured=measured,
        executions=(execution,),
        trajectories=(trajectory,),
        errors=errors,
    )


def _invalid_error(result: JudgmentResult) -> str:
    # The detailed provider error remains in the private JudgmentResult.  The
    # improver sees only the stable classification so a provider exception
    # cannot accidentally disclose credentials, host paths, or instructions.
    return result.invalid_reason or "invalid_measurement"


__all__ = ["project_observation"]

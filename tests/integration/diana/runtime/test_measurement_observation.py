"""Explicit development projection and protected calibration boundary."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

pytest.importorskip("alphahebe.optimization.lifecycle.contracts.improvement")

from alphadiana.measurement.contracts import (
    JudgeIdentity,
    JudgmentRequest,
    MeasurementUsage,
    ProtectedMeasurementError,
    invalid_judgment,
    parse_judgment_output,
)

from alphahebe.integrations.diana.runtime.measurement_observation import project_observation


def _request(
    *, scope: str = "development", solver_trajectory_ref: str | None = None
) -> JudgmentRequest:
    return JudgmentRequest(
        "dataset-2026-09-15",
        "item-1",
        0,
        "Compute 2 + 2.",
        "exactMatch",
        "4",
        scope=scope,
        solver_trajectory=({"type": "message", "role": "assistant", "content": "4"},),
        solver_trajectory_ref=solver_trajectory_ref,
    )


def _identity(request: JudgmentRequest) -> JudgeIdentity:
    return JudgeIdentity(
        "gpt-5.6",
        "xhigh",
        "a" * 64,
        "pi-0.1.0",
        "sha256:" + "b" * 64,
        request.dataset_revision,
        request.item_id,
        request.solver_record_digest,
        runtime_policy_digest="c" * 64,
        extension_digest="d" * 64,
    )


def _valid(*, solver_trajectory_ref: str | None = None):
    request = _request(solver_trajectory_ref=solver_trajectory_ref)
    result = parse_judgment_output(
        '{"verdict":"correct","rationale":"verified","evidence":["step-1"]}',
        sample_id=request.sample_id,
        identity=_identity(request),
        usage=MeasurementUsage(model_calls=1),
        execution_id="measurement-1",
        trace_ref="private://judge/measurement-1/normalized_trace.json",
    )
    return request, result


def test_development_observation_only_emits_explicit_metric_and_solver_trace():
    solver_trajectory_ref = "solver://sha256/" + "e" * 64
    request, result = _valid(solver_trajectory_ref=solver_trajectory_ref)
    observation = project_observation(
        request,
        result,
        run_id="run-1",
        target_version_id="solver-v1",
        execution_id="measurement-1",
        measurement_name="dev_judge_accuracy",
    )
    assert observation.valid is True
    assert observation.permitted_measurements == ("dev_judge_accuracy",)
    assert dict(observation.measured) == {"dev_judge_accuracy": 1.0}
    assert observation.executions[0].kind == "measurement"
    assert observation.executions[0].status == "complete"
    assert observation.trajectories[0].location == solver_trajectory_ref
    assert observation.trajectories[0].available is False
    assert "no trusted resolver" in observation.trajectories[0].detail
    assert "private://judge" not in json.dumps(observation, default=str)


def test_invalid_judgment_is_invalid_observation_without_zero_measurement():
    request = _request()
    result = invalid_judgment(
        "timeout",
        sample_id=request.sample_id,
        identity=_identity(request),
        error="judge deadline exceeded",
        execution_id="measurement-timeout",
    )
    observation = project_observation(
        request,
        result,
        run_id="run-1",
        target_version_id="solver-v1",
        execution_id="measurement-timeout",
        measurement_name="dev_judge_accuracy",
    )
    assert observation.valid is False
    assert dict(observation.measured) == {}
    assert observation.permitted_measurements == ("dev_judge_accuracy",)
    assert observation.executions[0].status == "failed"
    assert observation.errors == ("timeout",)


@pytest.mark.parametrize("scope", ["calibration", "holdout"])
def test_protected_item_level_results_never_become_improver_observations(scope: str):
    request = _request(scope=scope)
    result = parse_judgment_output(
        '{"verdict":"correct","rationale":"verified","evidence":["step-1"]}',
        sample_id=request.sample_id,
        identity=_identity(request),
        execution_id="measurement-protected",
    )
    with pytest.raises(ProtectedMeasurementError, match="protected"):
        project_observation(
            request,
            result,
            run_id="run-1",
            target_version_id="solver-v1",
            execution_id="measurement-protected",
            scope=scope,
            measurement_name="dev_judge_accuracy",
        )


def test_projection_rejects_caller_scope_relabeling():
    request, result = _valid()
    with pytest.raises(ValueError, match="relabel"):
        project_observation(
            request,
            result,
            run_id="run-1",
            target_version_id="solver-v1",
            execution_id="measurement-1",
            scope="calibration",
        )


def test_projection_rejects_result_without_execution_identity():
    request, result = _valid()
    with pytest.raises(ValueError, match="does not bind the measurement execution"):
        project_observation(
            request,
            replace(result, execution_id=None),
            run_id="run-1",
            target_version_id="solver-v1",
            execution_id="measurement-1",
        )


def test_inline_solver_trajectory_is_unavailable_without_a_persisted_reference():
    request, result = _valid()
    observation = project_observation(
        request,
        result,
        run_id="run-1",
        target_version_id="solver-v1",
        execution_id="measurement-1",
    )
    assert observation.trajectories[0].available is False
    assert "no persisted resolver" in observation.trajectories[0].detail


def test_development_measurement_is_empty_until_caller_declares_a_name():
    request, result = _valid()
    observation = project_observation(
        request,
        result,
        run_id="run-1",
        target_version_id="solver-v1",
        execution_id="measurement-1",
    )
    assert observation.permitted_measurements == ()
    assert dict(observation.measured) == {}

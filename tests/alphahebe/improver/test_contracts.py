"""Contract invariants for the improver records proposed in issue #9."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from alphahebe.improver import (
    IMPROVER_CONTRACT_SCHEMA,
    DataReference,
    ExecutionReference,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    MethodCapability,
    MethodPrerequisite,
    Observation,
    TrajectoryReference,
    ValidationPlan,
)
from alphahebe.search.model.training import TrainingCost


def valid_observation(**overrides) -> Observation:
    fields = {
        "run_id": "run-1",
        "target_version_id": "version-a",
        "target_kind": "model",
        "valid": True,
        "permitted_measurements": ("dev_score",),
    }
    fields.update(overrides)
    return Observation(**fields)


def sft_capability(**overrides) -> MethodCapability:
    fields = {
        "method": "sft",
        "target_kind": "model",
        "supported_artifacts": frozenset({"model_checkpoint"}),
        "available": True,
        "prerequisites": (MethodPrerequisite("training runtime", True),),
        "configuration_schema": {"type": "object", "required": ["total_steps"]},
    }
    fields.update(overrides)
    return MethodCapability(**fields)


def sft_plan(**overrides) -> ImprovementPlan:
    fields = {
        "parent_version_id": "version-a",
        "action": "improve_model",
        "method": "sft",
        "rationale": "fixture rationale",
        "configuration": {"total_steps": 2},
        "budget": ImprovementBudget(improver_calls=1, wall_seconds=60.0),
        "validation": ValidationPlan("dev_score"),
    }
    fields.update(overrides)
    return ImprovementPlan(**fields)


def load_walkthrough():
    example = Path(__file__).parents[3] / "examples" / "improver_contract_walkthrough.py"
    spec = importlib.util.spec_from_file_location("improver_walkthrough", example)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Observation ---


def test_invalid_observation_requires_errors():
    with pytest.raises(ValueError, match="must record why"):
        valid_observation(valid=False, errors=())


def test_missing_trajectory_needs_reason():
    with pytest.raises(ValueError, match="unavailable trajectory requires a reason"):
        TrajectoryReference(location="private/traj.jsonl", media_type="jsonl", available=False)


def test_permitted_measurements_are_unique():
    with pytest.raises(ValueError, match="unique"):
        valid_observation(permitted_measurements=("dev_score", "dev_score"))


def test_permits_declares_visibility():
    observation = valid_observation()
    assert observation.permits("dev_score")
    assert not observation.permits("heldout_final_audit")


def test_schema_version_defaults_and_is_validated():
    assert valid_observation().schema_version == IMPROVER_CONTRACT_SCHEMA
    with pytest.raises(ValueError, match="schema_version"):
        valid_observation(schema_version=" ")


def test_cancelled_execution_reference_needs_no_error():
    reference = ExecutionReference(execution_id="e1", kind="measurement", status="cancelled")
    assert reference.error is None


def test_unknown_execution_status_is_rejected():
    with pytest.raises(ValueError, match="'complete', 'failed' or 'cancelled'"):
        ExecutionReference(execution_id="e1", kind="measurement", status="blocked")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("permitted_measurements", "dev_score"),
        ("executions", "not-a-tuple"),
        ("trajectories", "not-a-tuple"),
        ("errors", "one error"),
    ],
)
def test_string_is_not_a_sequence(field, value):
    with pytest.raises(TypeError, match="not a string"):
        valid_observation(**{field: value})


# --- MethodCapability ---


def test_availability_must_match_prerequisites():
    with pytest.raises(ValueError, match="prerequisites"):
        sft_capability(
            available=True,
            prerequisites=(MethodPrerequisite("on-policy sampler", False),),
        )


def test_unavailable_method_requires_reason():
    with pytest.raises(ValueError, match="unavailable_reason"):
        sft_capability(
            available=False,
            prerequisites=(MethodPrerequisite("training runtime", False),),
        )


def test_available_method_has_no_reason():
    with pytest.raises(ValueError, match="must not carry"):
        sft_capability(unavailable_reason="stale reason")


def test_capability_target_kind_vocabulary_is_enforced():
    with pytest.raises(ValueError, match="capability target_kind"):
        sft_capability(target_kind="harness_config")


def test_supported_artifacts_rejects_plain_string():
    with pytest.raises(TypeError, match="not a string"):
        sft_capability(supported_artifacts="model_checkpoint")


def test_required_configuration_keys_read_the_schema():
    capability = sft_capability(configuration_schema={"required": ["total_steps", "learning_rate"]})
    assert capability.required_configuration_keys() == ("total_steps", "learning_rate")
    assert sft_capability(configuration_schema={}).required_configuration_keys() == ()


# --- ImprovementPlan ---


def test_improvement_requires_resolved_configuration():
    with pytest.raises(ValueError, match="fully resolved configuration"):
        sft_plan(configuration={})


def test_improvement_requires_budget():
    with pytest.raises(ValueError, match="explicit budget"):
        sft_plan(budget=None)


def test_improvement_requires_validation():
    with pytest.raises(ValueError, match="planned validation"):
        sft_plan(validation=None)


def test_non_improvement_has_no_method():
    with pytest.raises(ValueError, match="only meaningful"):
        sft_plan(action="investigate", method="sft")


def test_investigate_needs_no_method_budget_or_validation():
    plan = ImprovementPlan(
        parent_version_id="version-a",
        action="investigate",
        rationale="rerun diagnostics",
    )
    assert plan.method is None and plan.budget is None and plan.validation is None


def test_retain_and_stop_plans_stay_evidence_only():
    for action in ("retain", "stop"):
        plan = ImprovementPlan(
            parent_version_id="version-a",
            action=action,
            rationale="budget exhausted after measured no_improvement job-fixture-6",
            evidence_refs=("execution-9c11d0eef002",),
        )
        assert plan.method is None and plan.budget is None


def test_budget_rejects_nonpositive_wall_time():
    with pytest.raises(ValueError, match="wall_seconds"):
        ImprovementBudget(improver_calls=1, wall_seconds=0.0)


def test_budget_type_errors_are_type_errors():
    with pytest.raises(TypeError, match="improver_calls must be an integer"):
        ImprovementBudget(improver_calls="1", wall_seconds=60.0)


def test_budget_zero_cap_means_forbidden():
    budget = ImprovementBudget(improver_calls=0, wall_seconds=60.0)
    assert budget.improver_calls == 0


def test_digest_is_stable_and_input_sensitive():
    first = sft_plan()
    same = sft_plan()
    different = sft_plan(configuration={"total_steps": 4})
    assert first.digest == same.digest
    assert first.digest != different.digest


def test_digest_canonicalizes_frozensets():
    first = sft_plan(configuration={"total_steps": 2, "kinds": {"a", "b"}})
    same = sft_plan(configuration={"total_steps": 2, "kinds": {"b", "a"}})
    assert first.configuration["kinds"] == same.configuration["kinds"]
    assert first.digest == same.digest


def test_plan_rejects_non_encodable_values_at_construction():
    with pytest.raises(ValueError, match="canonically encodable"):
        sft_plan(configuration={"learning_rate": float("nan")})


# --- plan submission boundary ---


def test_rejects_parent_version_drift():
    plan = sft_plan(parent_version_id="version-b")
    with pytest.raises(ValueError, match="observed target version"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_non_improvement_actions_at_submission():
    plan = ImprovementPlan(
        parent_version_id="version-a", action="investigate", rationale="not submittable"
    )
    with pytest.raises(ValueError, match="only improvement actions"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_invalid_observation():
    observation = valid_observation(
        valid=False, errors=("measurement crashed before trajectories were recorded",)
    )
    with pytest.raises(ValueError, match="invalid; request investigation"):
        sft_plan().check_against(observation, sft_capability())


def test_rejects_unavailable_method():
    capability = sft_capability(
        available=False,
        unavailable_reason="no training runtime",
        prerequisites=(MethodPrerequisite("training runtime", False),),
    )
    with pytest.raises(ValueError, match="unavailable: no training runtime"):
        sft_plan().check_against(valid_observation(), capability)


def test_rejects_method_mismatch():
    plan = sft_plan(method="grpo")
    with pytest.raises(ValueError, match="differs from the capability"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_wrong_target_domain():
    with pytest.raises(ValueError, match="model-targeted"):
        sft_plan().check_against(valid_observation(), sft_capability(target_kind="harness"))


def test_rejects_model_plan_against_harness_observation():
    observation = valid_observation(target_kind="harness_config")
    with pytest.raises(ValueError, match="model observation"):
        sft_plan().check_against(observation, sft_capability())


def test_rejects_harness_plan_against_model_observation():
    harness_capability = MethodCapability(
        method="gepa",
        target_kind="harness",
        supported_artifacts=frozenset({"prompt"}),
        available=True,
    )
    plan = ImprovementPlan(
        parent_version_id="version-a",
        action="improve_harness",
        method="gepa",
        rationale="fixture",
        configuration={"max_candidates": 2},
        budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0),
        validation=ValidationPlan("dev_score"),
    )
    with pytest.raises(ValueError, match="harness observation"):
        plan.check_against(valid_observation(), harness_capability)


def test_rejects_budget_that_forbids_the_submission():
    plan = sft_plan(budget=ImprovementBudget(improver_calls=0, wall_seconds=60.0))
    with pytest.raises(ValueError, match="not covered by the plan budget"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_configuration_missing_schema_required_keys():
    plan = sft_plan(configuration={"learning_rate": 1e-5})
    with pytest.raises(ValueError, match="schema-required keys: \\['total_steps'\\]"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_hidden_measurement():
    plan = sft_plan(validation=ValidationPlan("heldout_final_audit"))
    with pytest.raises(ValueError, match="not.*optimization-visible"):
        plan.check_against(valid_observation(), sft_capability())


def test_accepts_matched_submission():
    sft_plan().check_against(valid_observation(), sft_capability())


# --- ImprovementJob ---


def test_live_job_carries_no_outcome():
    with pytest.raises(ValueError, match="no outcome or failure yet"):
        ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="running", outcome="improved")


def test_succeeded_job_requires_outcome():
    with pytest.raises(ValueError, match="reports a job outcome"):
        ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="succeeded")


def test_improvement_requires_load_and_measurement():
    with pytest.raises(ValueError, match="loaded and measured"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="improved",
            effective_version_id="version-b",
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=False,
        )


def test_improvement_requires_effective_version():
    with pytest.raises(ValueError, match="effective version"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="improved",
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=True,
        )


def test_improvement_requires_artifacts_and_measurements():
    with pytest.raises(ValueError, match="artifacts and measurements"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="improved",
            effective_version_id="version-b",
            validated=True,
        )


def test_no_improvement_requires_measurement_evidence():
    with pytest.raises(ValueError, match="artifacts and measurements"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="no_improvement",
            effective_version_id="version-b",
            validated=True,
        )


def test_no_improvement_requires_validation():
    with pytest.raises(ValueError, match="loaded and measured"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="no_improvement",
            effective_version_id="version-b",
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=None,
        )


def test_inconclusive_outcome_is_allowed_without_measurements():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        status="succeeded",
        outcome="inconclusive",
    )
    assert job.measurement_refs == () and job.validated is None


def test_terminal_failure_requires_classification():
    with pytest.raises(ValueError, match="classifies execution_error or invalid_measurement"):
        ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="failed", error="boom")


def test_failed_job_records_its_error():
    with pytest.raises(ValueError, match="records its error"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="failed",
            failure_kind="execution_error",
        )


def test_failed_job_cannot_claim_cancellation_kind():
    with pytest.raises(ValueError, match="classifies execution_error or invalid_measurement"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="failed",
            failure_kind="cancelled",
        )


def test_terminal_job_reports_no_outcome():
    with pytest.raises(ValueError, match="reports no outcome"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="cancelled",
            outcome="improved",
        )


def test_cancelled_job_is_classified_by_status_alone():
    cancelled = ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="cancelled")
    assert cancelled.failure_kind is None and cancelled.error is None


def test_uncertain_job_is_valid_and_unclassified():
    job = ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="uncertain")
    assert job.failure_kind is None and job.outcome is None


def test_uncertain_job_cannot_carry_failure_kind():
    with pytest.raises(ValueError, match="classified by its status alone"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="uncertain",
            failure_kind="execution_error",
        )


def test_distinguishes_failure_kinds():
    invalid = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        status="failed",
        failure_kind="invalid_measurement",
        error="scorer returned NaN",
    )
    cancelled = ImprovementJob(job_id="job-2", plan_digest="0" * 64, status="cancelled")
    assert invalid.failure_kind != cancelled.status
    assert invalid.error is not None and cancelled.error is None


def test_no_improvement_is_a_valid_outcome():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        status="succeeded",
        outcome="no_improvement",
        effective_version_id="version-b",
        artifacts=("version-b",),
        measurement_refs=("execution-1",),
        validated=True,
        cost=TrainingCost(wall_seconds=5.0),
    )
    assert job.outcome == "no_improvement" and job.validated is True


def test_unknown_cost_is_none_not_zero():
    job = ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="pending")
    assert job.cost.model_calls is None


def test_job_schema_version_is_validated():
    with pytest.raises(ValueError, match="schema_version"):
        ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="pending", schema_version="")


# --- sub-record and example checks ---


def test_data_reference_and_execution_reference_validation():
    with pytest.raises(ValueError, match="non-empty string"):
        DataReference(ref="", kind="dataset")
    with pytest.raises(ValueError, match="requires an error"):
        ExecutionReference(execution_id="e1", kind="measurement", status="failed", error=None)


def test_walkthrough_prints_fixture_banner_and_all_five_rejections(capsys):
    load_walkthrough().main()
    out = capsys.readouterr().out
    assert "constructed fixtures" in out
    for title in (
        "insufficient evidence refuses training",
        "missing GRPO prerequisites",
        "hidden held-out measurement",
        "improvement without an explicit budget",
        "configuration missing schema-required keys",
        "unvalidated improvement claim",
    ):
        assert title in out, f"missing rejection scenario: {title}"
    assert out.count("rejected:") == 6


def test_walkthrough_shows_retain_after_no_improvement(capsys):
    load_walkthrough().main()
    out = capsys.readouterr().out
    assert "retain decision" in out
    assert "no_improvement" in out

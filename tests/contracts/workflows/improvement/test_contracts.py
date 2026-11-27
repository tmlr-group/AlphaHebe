"""Contract invariants for the improver records proposed in issue #9."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from alphahebe.optimization.lifecycle.contracts.improvement import (
    IMPROVER_CONTRACT_SCHEMA,
    DataReference,
    ExecutionReference,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    JobUsage,
    MethodCapability,
    MethodPrerequisite,
    Observation,
    TrajectoryReference,
    ValidationPlan,
)
from alphahebe.optimization.lifecycle.contracts.training import TrainingCost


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
        "supported_artifacts": frozenset({"model"}),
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
        "evidence_refs": ("execution-1", "execution-2"),
        "configuration": {"total_steps": 2},
        "budget": ImprovementBudget(
            improver_calls=1, wall_seconds=60.0, target_measurements=1, training_steps=2
        ),
        "validation": ValidationPlan("dev_score"),
    }
    fields.update(overrides)
    return ImprovementPlan(**fields)


def load_walkthrough():
    example = (
        Path(__file__).parents[4]
        / "tests/fixtures/legacy_examples/workflows/improver_contract_walkthrough.py"
    )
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


def test_target_kind_vocabulary_is_enforced():
    with pytest.raises(ValueError, match="target_kind must be one of"):
        valid_observation(target_kind="dataset")


def test_plan_action_vocabulary_is_enforced():
    with pytest.raises(ValueError, match="action must be one of"):
        sft_plan(action="train")


def test_job_status_vocabulary_is_enforced():
    with pytest.raises(ValueError, match="status must be one of"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="done",
        )


def test_schema_version_defaults_and_is_validated():
    assert valid_observation().schema_version == IMPROVER_CONTRACT_SCHEMA
    with pytest.raises(ValueError, match="schema_version"):
        valid_observation(schema_version=" ")


@pytest.mark.parametrize("status", ["pending", "blocked", "cancelled"])
def test_non_failed_execution_references_needs_no_error(status):
    reference = ExecutionReference(execution_id="e1", kind="measurement", status=status)
    assert reference.error is None


def test_unknown_execution_status_is_rejected():
    with pytest.raises(ValueError, match="'complete', 'failed', 'cancelled'"):
        ExecutionReference(execution_id="e1", kind="measurement", status="done")


def test_execution_kind_vocabulary_is_enforced():
    with pytest.raises(ValueError, match="kind must be one of"):
        ExecutionReference(execution_id="e1", kind="audit", status="complete")
    training = ExecutionReference(execution_id="e1", kind="training", status="complete")
    assert training.kind == "training"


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


@pytest.mark.parametrize(
    "schema",
    [
        {"required": "total_steps"},
        {"required": ["total_steps", None]},
        {"required": ["total_steps", ""]},
    ],
)
def test_malformed_required_schema_is_rejected(schema):
    with pytest.raises(ValueError, match="'required' must be a list of non-empty strings"):
        sft_capability(configuration_schema=schema)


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


def test_evidence_only_actions_reject_budget_and_validation():
    with pytest.raises(ValueError, match="evidence-only"):
        ImprovementPlan(
            parent_version_id="version-a",
            action="investigate",
            rationale="not submittable",
            budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0),
        )
    with pytest.raises(ValueError, match="evidence-only"):
        ImprovementPlan(
            parent_version_id="version-a",
            action="stop",
            rationale="not submittable",
            validation=ValidationPlan("dev_score"),
        )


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


def test_budget_training_steps_zero_or_none_is_expressible():
    assert ImprovementBudget(improver_calls=1, wall_seconds=60.0).training_steps is None
    assert (
        ImprovementBudget(improver_calls=1, wall_seconds=60.0, training_steps=0).training_steps == 0
    )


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
    with pytest.raises(ValueError, match="canonically encodable"):
        sft_plan(configuration={"payload": bytearray(b"ab")})


def test_request_digest_ignores_rationale_and_evidence_order():
    first = sft_plan()
    reworded = sft_plan(
        rationale="the same submission described differently after a restart",
        evidence_refs=tuple(reversed(first.evidence_refs)),
    )
    assert first.evidence_refs != reworded.evidence_refs
    assert first.digest != reworded.digest
    assert first.request_digest == reworded.request_digest


def test_request_digest_distinguishes_attempts_by_budget_and_criteria():
    first = sft_plan()
    extended = sft_plan(
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=300.0, target_measurements=1, training_steps=2
        ),
    )
    same_budget_other_criteria = sft_plan(
        validation=ValidationPlan("dev_score", criteria={"compare": "baseline"}),
    )
    assert first.request_digest != extended.request_digest
    assert first.request_digest != same_budget_other_criteria.request_digest
    assert first.digest != extended.digest


def test_request_digest_is_sensitive_to_configuration():
    first = sft_plan()
    different = sft_plan(configuration={"total_steps": 4})
    assert first.request_digest != different.request_digest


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
        budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0, target_measurements=1),
        validation=ValidationPlan("dev_score"),
    )
    with pytest.raises(ValueError, match="harness observation"):
        plan.check_against(valid_observation(), harness_capability)


def test_rejects_budget_that_forbids_the_submission():
    plan = sft_plan(
        budget=ImprovementBudget(improver_calls=0, wall_seconds=60.0, target_measurements=1)
    )
    with pytest.raises(ValueError, match="not covered by the plan budget"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_budget_that_forbids_the_validation_measurement():
    plan = sft_plan(
        budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0, target_measurements=0)
    )
    with pytest.raises(ValueError, match="validation measurement is not covered"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_uncapped_configured_training_steps():
    plan = sft_plan(
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=60.0, target_measurements=1, training_steps=None
        )
    )
    with pytest.raises(ValueError, match="must cap them"):
        plan.check_against(valid_observation(), sft_capability())


def test_rejects_training_step_cap_below_configured_steps():
    plan = sft_plan(
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=60.0, target_measurements=1, training_steps=1
        )
    )
    with pytest.raises(ValueError, match="does not cover the configured steps"):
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
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="running",
            outcome="improved",
        )


def test_succeeded_job_requires_outcome():
    with pytest.raises(ValueError, match="reports a job outcome"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
        )


@pytest.mark.parametrize("outcome", ["improved", "no_improvement"])
def test_measured_outcome_requires_load_and_measurement(outcome):
    with pytest.raises(ValueError, match="loaded and measured"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome=outcome,
            effective_version_id="version-b",
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=False,
        )


@pytest.mark.parametrize("outcome", ["improved", "no_improvement"])
def test_measured_outcome_requires_effective_version(outcome):
    with pytest.raises(ValueError, match="effective version"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome=outcome,
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=True,
        )


@pytest.mark.parametrize("outcome", ["improved", "no_improvement"])
def test_measured_outcome_requires_artifacts_and_measurements(outcome):
    with pytest.raises(ValueError, match="artifacts and measurements"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome=outcome,
            effective_version_id="version-b",
            validated=True,
        )


def test_inconclusive_outcome_is_allowed_without_measurements():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="succeeded",
        outcome="inconclusive",
    )
    assert job.measurement_refs == () and job.validated is None


def test_terminal_failure_requires_classification():
    with pytest.raises(ValueError, match="classifies execution_error or invalid_measurement"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="failed",
            error="boom",
        )


def test_failed_job_records_a_real_error():
    with pytest.raises(ValueError, match="records its error"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="failed",
            failure_kind="execution_error",
        )
    with pytest.raises(ValueError, match="error must be a non-empty string"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="failed",
            failure_kind="execution_error",
            error="   ",
        )
    with pytest.raises(ValueError, match="error must be a non-empty string"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="failed",
            failure_kind="execution_error",
            error=5,
        )


def test_failed_job_cannot_claim_cancellation_kind():
    with pytest.raises(ValueError, match="classifies execution_error or invalid_measurement"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="failed",
            failure_kind="cancelled",
        )


def test_terminal_job_reports_no_outcome():
    with pytest.raises(ValueError, match="reports no outcome"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="cancelled",
            outcome="improved",
        )


def test_cancelled_job_is_classified_by_status_alone():
    cancelled = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="cancelled",
    )
    assert cancelled.failure_kind is None and cancelled.error is None


def test_uncertain_job_is_valid_unclassified_and_may_explain():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="uncertain",
        error="worker lost contact after restart",
    )
    assert job.failure_kind is None and job.outcome is None


def test_uncertain_job_cannot_carry_failure_kind():
    with pytest.raises(ValueError, match="classified by its status alone"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="uncertain",
            error="worker lost contact after restart",
            failure_kind="execution_error",
        )


def test_no_improvement_is_a_valid_outcome():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="succeeded",
        outcome="no_improvement",
        effective_version_id="version-b",
        artifacts=("version-b",),
        measurement_refs=("execution-1",),
        validated=True,
        cost=TrainingCost(wall_seconds=5.0),
        usage=JobUsage(improver_calls=1, target_measurements=1, wall_seconds=5.0),
    )
    assert job.outcome == "no_improvement" and job.validated is True


def test_unknown_cost_is_none_not_zero():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
    )
    assert job.cost.model_calls is None
    assert job.usage == JobUsage()


def test_effective_version_id_is_validated_when_present():
    with pytest.raises(ValueError, match="effective_version_id"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            effective_version_id=" ",
        )
    with pytest.raises(ValueError, match="effective_version_id"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            effective_version_id=123,
        )


def test_job_schema_version_is_validated():
    with pytest.raises(ValueError, match="schema_version"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            schema_version="",
        )


def test_plan_digest_must_be_a_hex_digest():
    with pytest.raises(ValueError, match="64-character lowercase hex"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="not-a-digest",
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
        )


def test_validated_must_be_bool_or_none():
    with pytest.raises(TypeError, match="validated must be a boolean"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome="inconclusive",
            validated="yes",
        )


def test_run_linkage_fields_are_required_for_submitted_jobs():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
    )
    assert job.run_id == "run-1" and job.submitted_at is None
    with pytest.raises(ValueError, match="run_id"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id=" ",
            request_digest="0" * 64,
            status="pending",
        )
    with pytest.raises(ValueError, match="request_digest is required linkage"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="abc",
            status="pending",
        )
    with pytest.raises(TypeError):
        ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="pending")


def test_usage_must_be_a_job_usage():
    with pytest.raises(TypeError, match="usage must be a JobUsage"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            usage={},
        )


def test_usage_rejects_negative_and_non_integer_counts():
    with pytest.raises(ValueError, match="non-negative"):
        JobUsage(training_steps=-1)
    with pytest.raises(TypeError, match="integer or None"):
        JobUsage(diagnostics="many")
    with pytest.raises(ValueError, match="wall_seconds"):
        JobUsage(wall_seconds=float("nan"))


def test_usage_records_measured_categories():
    usage = JobUsage(improver_calls=1, target_measurements=1, training_steps=8, wall_seconds=12.5)
    assert usage.diagnostics is None and usage.training_steps == 8


# --- round-2 semantics: observed values, live cancellation, job identity ---


def test_measured_values_must_be_permitted_fields():
    with pytest.raises(ValueError, match="not optimization-visible"):
        valid_observation(measured={"heldout_final_audit": 0.9})
    observation = valid_observation(measured={"dev_score": 0.5})
    assert observation.measured["dev_score"] == 0.5
    assert "dev_token_usage" not in observation.measured


def test_measured_values_must_be_finite_numbers():
    with pytest.raises(TypeError, match="numeric"):
        valid_observation(measured={"dev_score": "0.5"})
    with pytest.raises(ValueError, match="finite"):
        valid_observation(measured={"dev_score": float("nan")})


@pytest.mark.parametrize("steps", [8.0, "8", True, 0, -1])
def test_total_steps_must_be_a_positive_integer(steps):
    plan = sft_plan(configuration={"total_steps": steps})
    with pytest.raises(ValueError, match="total_steps must be a positive integer"):
        plan.check_against(valid_observation(), sft_capability())


def test_uncertain_job_requires_its_reason():
    with pytest.raises(ValueError, match="records why contact was lost"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="uncertain",
        )


def test_succeeded_job_carries_no_error():
    with pytest.raises(ValueError, match="carries no error"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome="inconclusive",
            error="stale note",
        )


@pytest.mark.parametrize(
    "usage",
    [
        JobUsage(),
        JobUsage(improver_calls=0, target_measurements=1),
        JobUsage(improver_calls=1, target_measurements=0),
    ],
)
def test_measured_outcomes_record_consumed_usage(usage):
    with pytest.raises(ValueError, match="records the usage it actually consumed"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome="improved",
            effective_version_id="version-b",
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            validated=True,
            cost=TrainingCost(wall_seconds=5.0),
            usage=usage,
        )


def test_cancelling_is_a_live_status():
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="cancelling",
    )
    assert job.outcome is None and job.failure_kind is None
    with pytest.raises(ValueError, match="no outcome or failure yet"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="cancelling",
            outcome="improved",
        )


def test_job_request_digest_is_validated():
    with pytest.raises(ValueError, match="request_digest is required linkage"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="not-hex",
            status="pending",
        )
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
    )
    assert job.request_digest == "0" * 64


def test_submitted_at_must_be_iso8601():
    with pytest.raises(ValueError, match="ISO 8601"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            submitted_at="tomorrow",
        )
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
        submitted_at="2026-09-14T12:00:00+00:00",
    )
    assert job.submitted_at == "2026-09-14T12:00:00+00:00"
    zulu = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
        submitted_at="2026-09-14T12:00:00Z",
    )
    assert zulu.submitted_at == "2026-09-14T12:00:00Z"


def test_job_carries_the_plan_request_digest():
    plan = sft_plan()
    job = ImprovementJob(
        job_id="job-1",
        plan_digest=plan.digest,
        run_id="run-1",
        request_digest=plan.request_digest,
        status="pending",
    )
    assert job.request_digest == plan.request_digest


def test_frozen_mappings_reject_mutation():
    plan = sft_plan()
    capability = sft_capability()
    job = ImprovementJob(
        job_id="job-1",
        plan_digest="0" * 64,
        run_id="run-1",
        request_digest="0" * 64,
        status="pending",
    )
    with pytest.raises(TypeError):
        plan.configuration["total_steps"] = 4
    with pytest.raises(TypeError):
        capability.configuration_schema["required"] = []
    with pytest.raises(TypeError):
        job.effective_configuration["total_steps"] = 4


# --- vocabulary exports ---


def test_vocabulary_constants_are_exported():
    import alphahebe.optimization.lifecycle.contracts.improvement as contracts
    import alphahebe.optimization.lifecycle.contracts.improvement as package

    for name in (
        "TARGET_KINDS",
        "HARNESS_TARGET_KINDS",
        "CAPABILITY_TARGET_KINDS",
        "EXECUTION_KINDS",
        "PLAN_ACTIONS",
        "IMPROVE_ACTIONS",
        "JOB_STATUSES",
        "LIVE_JOB_STATUSES",
        "JOB_FAILURE_KINDS",
        "JOB_OUTCOMES",
        "MEASURED_OUTCOMES",
    ):
        assert name in package.__all__, f"{name} missing from package exports"
        assert hasattr(contracts, name)


# --- sub-record and example checks ---


def test_data_reference_and_execution_reference_validation():
    with pytest.raises(ValueError, match="non-empty string"):
        DataReference(ref="", kind="dataset")
    with pytest.raises(ValueError, match="requires an error"):
        ExecutionReference(execution_id="e1", kind="measurement", status="failed", error=None)


def test_walkthrough_prints_fixture_banner_and_all_seven_rejections(capsys):
    load_walkthrough().main()
    out = capsys.readouterr().out
    assert "constructed fixtures" in out
    for title in (
        "insufficient evidence refuses training",
        "missing GRPO prerequisites",
        "hidden held-out measurement",
        "improvement without an explicit budget",
        "configuration missing schema-required keys",
        "training-step cap below configured steps",
        "unvalidated improvement claim",
    ):
        assert title in out, f"missing rejection scenario: {title}"
    assert out.count("rejected:") == 7
    assert "retain decision" in out and "no_improvement" in out


def test_walkthrough_configuration_binds_a_real_training_request():
    module = load_walkthrough()
    configuration = module.fixture_sft_configuration()
    request = module.ModelTrainingRequest.from_dict(configuration)
    assert request.algorithm == "sft"
    assert request.total_steps == 8
    rerun = module.fixture_sft_configuration()
    assert module.ModelTrainingRequest.from_dict(rerun).digest == request.digest


# --- type guards across record families ---


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trajectories", ("not-a-reference",)),
        ("executions", ("not-a-reference",)),
        ("errors", (42,)),
    ],
)
def test_observation_item_types_are_enforced(field, value):
    with pytest.raises((TypeError, ValueError)):
        valid_observation(**{field: value})


def test_capability_item_types_are_enforced():
    with pytest.raises(TypeError, match="prerequisites must contain"):
        sft_capability(prerequisites=("runtime",))
    with pytest.raises(TypeError, match="available must be a boolean"):
        sft_capability(available="yes")
    with pytest.raises(ValueError, match="must declare its supported artifacts"):
        sft_capability(supported_artifacts=frozenset())


def test_prerequisite_satisfied_must_be_boolean():
    with pytest.raises(TypeError, match="satisfied must be a boolean"):
        MethodPrerequisite("runtime", "yes")


def test_trajectory_available_must_be_boolean():
    with pytest.raises(TypeError, match="available must be a boolean"):
        TrajectoryReference(location="l", media_type="jsonl", available="yes")


def test_plan_item_types_are_enforced():
    with pytest.raises(TypeError, match="data_refs must contain"):
        sft_plan(data_refs=("selection",))
    with pytest.raises(TypeError, match="validation must be a ValidationPlan"):
        sft_plan(validation={"measurement": "dev_score"})
    with pytest.raises(TypeError, match="budget must be an ImprovementBudget"):
        sft_plan(budget={"improver_calls": 1})


def test_check_against_type_guards():
    with pytest.raises(TypeError, match="observation must be an Observation"):
        sft_plan().check_against("observation", sft_capability())
    with pytest.raises(TypeError, match="capability must be a MethodCapability"):
        sft_plan().check_against(valid_observation(), "capability")


def test_budget_value_errors_are_enforced():
    with pytest.raises(ValueError, match="diagnostics must be non-negative"):
        ImprovementBudget(improver_calls=1, wall_seconds=60.0, diagnostics=-1)
    with pytest.raises(ValueError, match="training_steps"):
        ImprovementBudget(improver_calls=1, wall_seconds=60.0, training_steps=-1)
    with pytest.raises(TypeError, match="wall_seconds must be numeric"):
        ImprovementBudget(improver_calls=1, wall_seconds="60")


def test_succeeded_job_cannot_carry_failure_kind():
    with pytest.raises(ValueError, match="succeeded job carries no failure"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="succeeded",
            outcome="inconclusive",
            failure_kind="execution_error",
        )


@pytest.mark.parametrize("status", ["cancelled", "uncertain"])
def test_terminal_non_failed_jobs_are_classified_by_status_alone(status):
    fields = {"status": status}
    if status == "uncertain":
        fields["error"] = "worker lost contact after restart"
    with pytest.raises(ValueError, match="classified by its status alone"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            failure_kind="execution_error",
            **fields,
        )


def test_job_cost_must_be_training_cost():
    with pytest.raises(TypeError, match="cost must be a TrainingCost"):
        ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            run_id="run-1",
            request_digest="0" * 64,
            status="pending",
            cost={},
        )


def test_improvement_requires_a_method_name():
    with pytest.raises(ValueError, match="method must be a non-empty string"):
        ImprovementPlan(
            parent_version_id="version-a",
            action="improve_model",
            method="",
            rationale="fixture",
            configuration={"total_steps": 2},
            budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0),
            validation=ValidationPlan("dev_score"),
        )

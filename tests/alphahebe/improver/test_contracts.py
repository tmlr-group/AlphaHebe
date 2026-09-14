"""Contract invariants for the improver records proposed in issue #9."""

from __future__ import annotations

import pytest

from alphahebe.improver import (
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


class TestObservation:
    def test_invalid_observation_requires_errors(self):
        with pytest.raises(ValueError, match="must record why"):
            valid_observation(valid=False, errors=())

    def test_missing_trajectory_needs_reason(self):
        with pytest.raises(ValueError, match="unavailable trajectory requires a reason"):
            TrajectoryReference(location="private/traj.jsonl", media_type="jsonl", available=False)

    def test_permitted_measurements_are_unique(self):
        with pytest.raises(ValueError, match="unique"):
            valid_observation(permitted_measurements=("dev_score", "dev_score"))

    def test_permits_declares_visibility(self):
        observation = valid_observation()
        assert observation.permits("dev_score")
        assert not observation.permits("heldout_final_audit")


class TestMethodCapability:
    def test_availability_must_match_prerequisites(self):
        with pytest.raises(ValueError, match="prerequisites"):
            sft_capability(
                available=True,
                prerequisites=(MethodPrerequisite("on-policy sampler", False),),
            )

    def test_unavailable_method_requires_reason(self):
        with pytest.raises(ValueError, match="unavailable_reason"):
            sft_capability(
                available=False,
                prerequisites=(MethodPrerequisite("training runtime", False),),
            )

    def test_available_method_has_no_reason(self):
        with pytest.raises(ValueError, match="must not carry"):
            sft_capability(unavailable_reason="stale reason")


class TestImprovementPlan:
    def test_improvement_requires_resolved_configuration(self):
        with pytest.raises(ValueError, match="fully resolved configuration"):
            sft_plan(configuration={})

    def test_improvement_requires_budget(self):
        with pytest.raises(ValueError, match="explicit budget"):
            sft_plan(budget=None)

    def test_improvement_requires_validation(self):
        with pytest.raises(ValueError, match="planned validation"):
            sft_plan(validation=None)

    def test_non_improvement_has_no_method(self):
        with pytest.raises(ValueError, match="only meaningful"):
            sft_plan(action="investigate", method="sft")

    def test_investigate_needs_no_method_or_budget(self):
        plan = ImprovementPlan(
            parent_version_id="version-a",
            action="investigate",
            rationale="rerun diagnostics",
        )
        assert plan.method is None

    def test_budget_rejects_nonpositive_wall_time(self):
        with pytest.raises(ValueError, match="wall_seconds"):
            ImprovementBudget(improver_calls=1, wall_seconds=0.0)

    def test_budget_zero_cap_means_forbidden(self):
        budget = ImprovementBudget(improver_calls=0, wall_seconds=60.0)
        assert budget.improver_calls == 0

    def test_digest_is_stable_and_input_sensitive(self):
        first = sft_plan()
        same = sft_plan()
        different = sft_plan(configuration={"total_steps": 4})
        assert first.digest == same.digest
        assert first.digest != different.digest


class TestPlanBoundary:
    def test_rejects_parent_version_drift(self):
        plan = sft_plan(parent_version_id="version-b")
        with pytest.raises(ValueError, match="observed target version"):
            plan.check_against(valid_observation(), sft_capability())

    def test_rejects_invalid_observation(self):
        observation = valid_observation(
            valid=False, errors=("measurement crashed before trajectories were recorded",)
        )
        with pytest.raises(ValueError, match="invalid; request investigation"):
            sft_plan().check_against(observation, sft_capability())

    def test_rejects_unavailable_method(self):
        capability = sft_capability(
            available=False,
            unavailable_reason="no training runtime",
            prerequisites=(MethodPrerequisite("training runtime", False),),
        )
        with pytest.raises(ValueError, match="unavailable: no training runtime"):
            sft_plan().check_against(valid_observation(), capability)

    def test_rejects_method_mismatch(self):
        plan = sft_plan(method="grpo")
        with pytest.raises(ValueError, match="differs from the capability"):
            plan.check_against(valid_observation(), sft_capability())

    def test_rejects_wrong_target_domain(self):
        with pytest.raises(ValueError, match="model-targeted"):
            sft_plan().check_against(valid_observation(), sft_capability(target_kind="harness"))

    def test_rejects_hidden_measurement(self):
        plan = sft_plan(validation=ValidationPlan("heldout_final_audit"))
        with pytest.raises(ValueError, match="not.*optimization-visible"):
            plan.check_against(valid_observation(), sft_capability())

    def test_rejects_harness_plan_against_model_observation(self):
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

    def test_accepts_matched_submission(self):
        sft_plan().check_against(valid_observation(), sft_capability())


class TestImprovementJob:
    def test_live_job_carries_no_outcome(self):
        with pytest.raises(ValueError, match="no outcome or failure yet"):
            ImprovementJob(
                job_id="job-1", plan_digest="0" * 64, status="running", outcome="improved"
            )

    def test_succeeded_job_requires_outcome(self):
        with pytest.raises(ValueError, match="reports a job outcome"):
            ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="succeeded")

    def test_improvement_requires_load_and_measurement(self):
        with pytest.raises(ValueError, match="loaded and measured"):
            ImprovementJob(
                job_id="job-1",
                plan_digest="0" * 64,
                status="succeeded",
                outcome="improved",
                artifacts=("version-b",),
                measurement_refs=("execution-1",),
                validated=False,
            )

    def test_improvement_requires_artifacts_and_measurements(self):
        with pytest.raises(ValueError, match="artifacts and measurements"):
            ImprovementJob(
                job_id="job-1",
                plan_digest="0" * 64,
                status="succeeded",
                outcome="improved",
                validated=True,
            )

    def test_terminal_failure_requires_classification(self):
        with pytest.raises(ValueError, match="classify its failure"):
            ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="failed", error="boom")

    def test_failed_job_records_its_error(self):
        with pytest.raises(ValueError, match="records its error"):
            ImprovementJob(
                job_id="job-1",
                plan_digest="0" * 64,
                status="failed",
                failure_kind="execution_error",
            )

    def test_distinguishes_failure_kinds(self):
        invalid = ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="failed",
            failure_kind="invalid_measurement",
            error="scorer returned NaN",
        )
        cancelled = ImprovementJob(
            job_id="job-2",
            plan_digest="0" * 64,
            status="cancelled",
            failure_kind="cancelled",
        )
        assert invalid.failure_kind != cancelled.failure_kind
        assert invalid.status == "failed" and cancelled.status == "cancelled"

    def test_no_improvement_is_a_valid_outcome(self):
        job = ImprovementJob(
            job_id="job-1",
            plan_digest="0" * 64,
            status="succeeded",
            outcome="no_improvement",
            validated=True,
            artifacts=("version-b",),
            measurement_refs=("execution-1",),
            cost=TrainingCost(wall_seconds=5.0),
        )
        assert job.outcome == "no_improvement"

    def test_unknown_cost_is_none_not_zero(self):
        job = ImprovementJob(job_id="job-1", plan_digest="0" * 64, status="pending")
        assert job.cost.model_calls is None


class TestWalkthroughExample:
    def test_example_runs_and_reports_fixture_status(self, capsys):
        import importlib.util
        from pathlib import Path

        example = Path(__file__).parents[3] / "examples" / "improver_contract_walkthrough.py"
        spec = importlib.util.spec_from_file_location("improver_walkthrough", example)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main()
        out = capsys.readouterr().out
        assert "constructed fixtures" in out
        assert "rejected:" in out


def test_data_reference_and_execution_reference_validation():
    with pytest.raises(ValueError):
        DataReference(ref="", kind="dataset")
    with pytest.raises(ValueError):
        ExecutionReference(execution_id="e1", kind="measurement", status="failed", error=None)

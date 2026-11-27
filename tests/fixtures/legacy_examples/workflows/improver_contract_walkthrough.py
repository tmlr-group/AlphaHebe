"""Walkthrough of the improver shared contracts (issue #9, A proposal).

Everything below is a constructed fixture: no model endpoint, Diana harness or
training backend is contacted. The plan configuration embeds a real,
deterministic ``ModelTrainingRequest`` payload so the fixture exercises the
shape B's executor actually binds. The example shows one complete
observation -> plan -> job -> result path and the required failure paths so B
can validate execution feasibility against the same records.

Run: python -m tests.fixtures.legacy_examples.workflows.improver_contract_walkthrough
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace

from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint
from alphahebe.optimization.lifecycle.contracts.improvement import (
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
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.serialization import dumps
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest, TrainingCost
from alphahebe.optimization.methods.model.sft.selection import SFTSelection

SFT_REQUIRED_KEYS = (
    "algorithm",
    "checkpoint",
    "data_selection",
    "learning_rate",
    "max_prompt_tokens",
    "micro_batch_size",
    "sampling",
    "total_steps",
)


def show(title: str, value: object) -> None:
    print(f"\n== [fixture] {title} ==")
    print(dumps(value))


def rejection(title: str, expected: str, build):
    try:
        build()
    except (ValueError, TypeError) as exc:
        if expected not in str(exc):
            raise AssertionError(f"{title} failed for an unexpected reason: {exc}") from exc
        print(f"\n== [fixture] {title} ==\nrejected: {exc}")
    else:
        raise AssertionError(f"{title} was accepted")


def fixture_observation() -> Observation:
    return Observation(
        run_id="fixture-run",
        target_version_id="version-cfea7960f0b7",
        target_kind="model",
        valid=True,
        permitted_measurements=("dev_exact_match", "dev_token_usage"),
        measured={"dev_exact_match": 0.5},
        executions=(
            ExecutionReference(
                execution_id="execution-8f559d78a547",
                kind="measurement",
                status="complete",
            ),
        ),
        trajectories=(
            TrajectoryReference(
                location="runs/fixture/private/measurement/trajectory.jsonl",
                media_type="application/jsonl",
                available=True,
            ),
        ),
    )


GRPO_REQUIRED_KEYS = tuple(key for key in SFT_REQUIRED_KEYS if key != "data_selection")


def fixture_capabilities() -> tuple[MethodCapability, ...]:
    return (
        MethodCapability(
            method="sft",
            target_kind="model",
            supported_artifacts=frozenset({"model"}),
            available=True,
            prerequisites=(
                MethodPrerequisite("eligible training data", True),
                MethodPrerequisite("training runtime", True),
            ),
            configuration_schema={"type": "object", "required": list(SFT_REQUIRED_KEYS)},
        ),
        MethodCapability(
            method="grpo",
            target_kind="model",
            supported_artifacts=frozenset({"model"}),
            available=False,
            unavailable_reason="no on-policy sampler for this harness",
            prerequisites=(
                MethodPrerequisite("on-policy sampler", False, "harness lacks grouped sampling"),
            ),
            configuration_schema={"type": "object", "required": list(GRPO_REQUIRED_KEYS)},
        ),
    )


def fixture_sft_configuration() -> dict:
    """A deterministic, bindable ``ModelTrainingRequest`` payload."""

    checkpoint = ModelCheckpoint(
        directory="/opt/fixtures/fixture-checkpoint",
        format="fixture",
        files=(
            CheckpointFile(path="chat_template.jinja", size=7, sha256="e" * 64),
            CheckpointFile(path="model.safetensors", size=16, sha256="d" * 64),
            CheckpointFile(path="tokenizer.json", size=2, sha256="f" * 64),
        ),
        tokenizer_files=("tokenizer.json",),
        template_files=("chat_template.jinja",),
    )
    sampling = SamplingPlan(
        round_id="fixture-round",
        policy=checkpoint.policy,
        task_ids=("task-1", "task-2"),
        group_size=2,
        max_new_tokens=16,
        temperature=1.0,
        seed=7,
    )
    request = ModelTrainingRequest(
        algorithm="sft",
        checkpoint=checkpoint,
        sampling=sampling,
        total_steps=8,
        learning_rate=1e-5,
        micro_batch_size=2,
        max_prompt_tokens=512,
        data_selection=SFTSelection("success_only"),
    )
    return json.loads(json.dumps(asdict(request)))


def fixture_sft_plan() -> ImprovementPlan:
    return ImprovementPlan(
        parent_version_id="version-cfea7960f0b7",
        action="improve_model",
        method="sft",
        rationale=(
            "measurement execution-8f559d78a547 shows systematic format errors; "
            "eligible assistant-masked data exists for the observed checkpoint"
        ),
        evidence_refs=("execution-8f559d78a547",),
        data_refs=(DataReference("sha256:fixture-selection", "sft_selection_mask"),),
        configuration=fixture_sft_configuration(),
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=600.0,
            target_measurements=1,
            optimizer_calls=0,
            training_steps=8,
        ),
        validation=ValidationPlan(
            measurement="dev_exact_match",
            criteria={"compare": "baseline", "metric": "dev_exact_match"},
        ),
    )


def complete_path() -> None:
    observation = fixture_observation()
    capabilities = fixture_capabilities()
    plan = fixture_sft_plan()
    sft, _grpo = capabilities
    plan.check_against(observation, sft)

    pending = ImprovementJob(
        job_id="job-fixture-1",
        plan_digest=plan.digest,
        status="pending",
        request_digest=plan.request_digest,
        run_id="fixture-run",
        submitted_at="2026-09-14T12:00:00+00:00",
    )
    running = ImprovementJob(
        job_id="job-fixture-1",
        plan_digest=plan.digest,
        status="running",
        request_digest=plan.request_digest,
        effective_configuration={"total_steps": 8, "learning_rate": 1e-5},
        run_id="fixture-run",
        submitted_at="2026-09-14T12:00:00+00:00",
    )
    cancelling = ImprovementJob(
        job_id="job-fixture-8",
        plan_digest=plan.digest,
        status="cancelling",
        request_digest=plan.request_digest,
        effective_configuration={"total_steps": 8, "learning_rate": 1e-5},
        run_id="fixture-run",
        submitted_at="2026-09-14T12:00:00+00:00",
    )
    succeeded = ImprovementJob(
        job_id="job-fixture-1",
        plan_digest=plan.digest,
        status="succeeded",
        request_digest=plan.request_digest,
        effective_version_id="version-bbee8fa421b3",
        effective_configuration={"total_steps": 8, "learning_rate": 1e-5},
        artifacts=("version-bbee8fa421b3",),
        measurement_refs=("execution-9c11d0eef001",),
        cost=TrainingCost(model_calls=3, wall_seconds=12.5),
        usage=JobUsage(
            improver_calls=1,
            target_measurements=1,
            training_steps=8,
            wall_seconds=12.5,
        ),
        outcome="improved",
        validated=True,
        run_id="fixture-run",
        submitted_at="2026-09-14T12:00:00+00:00",
    )

    show("observation", observation)
    for capability in capabilities:
        show(f"capability {capability.method}", capability)
    show("plan", plan)
    print(f"\n== [fixture] plan digest (full record) ==\n{plan.digest}")
    print(f"\n== [fixture] plan request digest (submission identity) ==\n{plan.request_digest}")
    show("job pending", pending)
    show("job running", running)
    show("job cancelling (requested, not yet confirmed)", cancelling)
    show("job succeeded (result; fixture record, no live execution)", succeeded)


def failure_paths() -> None:
    observation = fixture_observation()
    capabilities = fixture_capabilities()
    sft, grpo = capabilities

    invalid_observation = Observation(
        run_id="fixture-run",
        target_version_id="version-cfea7960f0b7",
        target_kind="model",
        valid=False,
        errors=("measurement crashed before any trajectory was recorded",),
        permitted_measurements=("dev_exact_match",),
    )
    show("invalid observation", invalid_observation)

    def submit_despite_invalid_evidence():
        fixture_sft_plan().check_against(invalid_observation, sft)

    rejection(
        "insufficient evidence refuses training",
        "observation is invalid",
        submit_despite_invalid_evidence,
    )

    investigate = ImprovementPlan(
        parent_version_id="version-cfea7960f0b7",
        action="investigate",
        rationale="measurement failed; rerun diagnostics before deciding",
        evidence_refs=("execution-8f559d78a547",),
    )
    show("investigate decision (allowed)", investigate)

    def submit_grpo_without_prerequisites():
        ImprovementPlan(
            parent_version_id="version-cfea7960f0b7",
            action="improve_model",
            method="grpo",
            rationale="attempt grouped on-policy training",
            configuration={"total_steps": 4, "learning_rate": 1e-6, "group_size": 8},
            budget=ImprovementBudget(
                improver_calls=1, wall_seconds=600.0, training_steps=4, target_measurements=1
            ),
            validation=ValidationPlan("dev_exact_match"),
        ).check_against(observation, grpo)

    rejection(
        "missing GRPO prerequisites",
        "is unavailable",
        submit_grpo_without_prerequisites,
    )

    def submit_hidden_measurement():
        plan = fixture_sft_plan()
        hidden = replace(
            plan,
            validation=ValidationPlan("heldout_final_audit", criteria={"compare": "baseline"}),
        )
        hidden.check_against(observation, sft)

    rejection(
        "hidden held-out measurement",
        "not optimization-visible",
        submit_hidden_measurement,
    )

    def plan_without_budget():
        ImprovementPlan(
            parent_version_id="version-cfea7960f0b7",
            action="improve_model",
            method="sft",
            rationale="unbounded training is not submittable",
            configuration=fixture_sft_configuration(),
            validation=ValidationPlan("dev_exact_match"),
        )

    rejection(
        "improvement without an explicit budget",
        "explicit budget",
        plan_without_budget,
    )

    def submit_configuration_missing_required_keys():
        ImprovementPlan(
            parent_version_id="version-cfea7960f0b7",
            action="improve_model",
            method="sft",
            rationale="configuration is not fully resolved",
            configuration={"algorithm": "sft"},
            budget=ImprovementBudget(improver_calls=1, wall_seconds=600.0, target_measurements=1),
            validation=ValidationPlan("dev_exact_match"),
        ).check_against(observation, sft)

    rejection(
        "configuration missing schema-required keys",
        "schema-required keys",
        submit_configuration_missing_required_keys,
    )

    def submit_budget_below_configured_steps():
        ImprovementPlan(
            parent_version_id="version-cfea7960f0b7",
            action="improve_model",
            method="sft",
            rationale="cap contradicts the configured training steps",
            configuration=fixture_sft_configuration(),
            budget=ImprovementBudget(
                improver_calls=1, wall_seconds=600.0, target_measurements=1, training_steps=4
            ),
            validation=ValidationPlan("dev_exact_match"),
        ).check_against(observation, sft)

    rejection(
        "training-step cap below configured steps",
        "does not cover the configured steps",
        submit_budget_below_configured_steps,
    )

    failed = ImprovementJob(
        job_id="job-fixture-2",
        plan_digest="0" * 64,
        run_id="fixture-run",
        request_digest="0" * 64,
        status="failed",
        failure_kind="execution_error",
        error="training worker exited before step 1",
        cost=TrainingCost(wall_seconds=3.0),
    )
    show("job failed (execution_error)", failed)

    invalid = ImprovementJob(
        job_id="job-fixture-3",
        plan_digest="0" * 64,
        run_id="fixture-run",
        request_digest="0" * 64,
        status="failed",
        failure_kind="invalid_measurement",
        error="scorer produced NaN for 2 of 4 tasks",
        cost=TrainingCost(wall_seconds=8.0),
    )
    show("job failed (invalid_measurement)", invalid)

    cancelled = ImprovementJob(
        job_id="job-fixture-4",
        plan_digest="0" * 64,
        run_id="fixture-run",
        request_digest="0" * 64,
        status="cancelled",
        cost=TrainingCost(wall_seconds=1.5),
    )
    show("job cancelled (status is its own classification)", cancelled)

    uncertain = ImprovementJob(
        job_id="job-fixture-7",
        plan_digest="0" * 64,
        run_id="fixture-run",
        request_digest="0" * 64,
        status="uncertain",
        error="job worker lost contact after restart; reconcile before resubmitting",
    )
    show("job uncertain (reconcile, do not resubmit blindly)", uncertain)

    def claim_improvement_without_validation():
        ImprovementJob(
            job_id="job-fixture-5",
            plan_digest="0" * 64,
            run_id="fixture-run",
            request_digest="0" * 64,
            status="succeeded",
            effective_version_id="version-bbee8fa421b3",
            artifacts=("version-bbee8fa421b3",),
            measurement_refs=("execution-9c11d0eef001",),
            outcome="improved",
            validated=False,
        )

    rejection(
        "unvalidated improvement claim",
        "loaded and measured",
        claim_improvement_without_validation,
    )

    no_improvement = ImprovementJob(
        job_id="job-fixture-6",
        plan_digest="0" * 64,
        run_id="fixture-run",
        request_digest="0" * 64,
        status="succeeded",
        effective_version_id="version-bbee8fa421b3",
        artifacts=("version-bbee8fa421b3",),
        measurement_refs=("execution-9c11d0eef002",),
        cost=TrainingCost(model_calls=2, wall_seconds=10.0),
        usage=JobUsage(improver_calls=1, target_measurements=1, wall_seconds=10.0),
        outcome="no_improvement",
        validated=True,
    )
    show("valid result without improvement", no_improvement)

    retain = ImprovementPlan(
        parent_version_id="version-cfea7960f0b7",
        action="retain",
        rationale=(
            "measured no_improvement on execution-9c11d0eef002 and the budget no longer "
            "covers another improver call; keep the incumbent and stop this campaign"
        ),
        evidence_refs=("execution-9c11d0eef002",),
    )
    show("retain decision after no improvement and budget exhaustion", retain)


def main() -> None:
    print(
        "improver contract walkthrough — all records are constructed fixtures; "
        "no model, harness or training backend was contacted"
    )
    complete_path()
    failure_paths()


if __name__ == "__main__":
    main()

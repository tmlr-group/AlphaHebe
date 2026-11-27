"""Improver agent walkthrough with controlled execution fixtures (issue #9, A).

Runs the five required decision scenarios through the same contract-enforcing
tool backend a live session uses; only the model is scripted. Every result
below is a fixture result — fixture execution does not replace live
GPT-5.6 + Pi acceptance (see examples/workflows/improver_agent_live.py).

Run: python -m examples.workflows.improver_agent_fixture [--output runs/improver-fixture]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from alphahebe.optimization.control.improvement.contracts import (
    ExecutionReference,
    ImprovementBudget,
    Observation,
)
from alphahebe.optimization.control.improvement.tools import ImproverToolBackend
from alphahebe.workflows.improvement import ImproverCampaign, replay_campaign
from examples.workflows.fixtures import (
    FixtureJobStore,
    FixtureObservationSource,
    ScriptedCall,
    ScriptedJob,
    ScriptedRuntime,
    ScriptedTurn,
    fixture_sft_catalog,
)


def valid_observation() -> Observation:
    return Observation(
        run_id="run-fixture",
        target_version_id="version-baseline",
        target_kind="model",
        valid=True,
        permitted_measurements=("dev_exact_match",),
        measured={"dev_exact_match": 0.5},
        executions=(ExecutionReference("execution-fixture-1", "measurement", "complete"),),
    )


def invalid_observation() -> Observation:
    return Observation(
        run_id="run-fixture",
        target_version_id="version-baseline",
        target_kind="model",
        valid=False,
        errors=("measurement crashed before any trajectory was recorded",),
        permitted_measurements=("dev_exact_match",),
    )


def sft_plan(total_steps: int = 4, configuration: dict | None = None) -> dict:
    return {
        "action": "improve_model",
        "parent_version_id": "version-baseline",
        "method": "sft",
        "rationale": "fixture diagnosis citing execution-fixture-1",
        "evidence_refs": ["execution-fixture-1"],
        "configuration": configuration
        or {
            "algorithm": "sft",
            "checkpoint": "fixture-checkpoint",
            "sampling": "fixture-sampling-plan",
            "total_steps": total_steps,
        },
        "budget": {
            "improver_calls": 1,
            "wall_seconds": 600.0,
            "target_measurements": 1,
            "training_steps": total_steps,
        },
        "validation": {"measurement": "dev_exact_match"},
    }


def campaign_budget(**overrides) -> ImprovementBudget:
    fields = {
        "improver_calls": 4,
        "wall_seconds": 3600.0,
        "target_measurements": 4,
        "training_steps": 64,
    }
    fields.update(overrides)
    return ImprovementBudget(**fields)


def scenario_insufficient_evidence(journal: Path) -> ImproverCampaign:
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("observe", {}),
                    ScriptedCall("submit", sft_plan()),
                ),
                decision={
                    "action": "investigate",
                    "rationale": "measurement crashed; no trajectory evidence exists",
                    "evidence_refs": [],
                },
            ),
        )
    )
    return ImproverCampaign(
        backend=ImproverToolBackend(
            run_id="scenario-insufficient-evidence",
            observation_source=FixtureObservationSource(invalid_observation()),
            catalog=fixture_sft_catalog(),
            jobs=FixtureJobStore(),
            journal_dir=journal,
            budget=campaign_budget(),
        ),
        runtime=runtime,
    )


def scenario_invalid_configuration(journal: Path) -> ImproverCampaign:
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(ScriptedCall("submit", sft_plan(configuration={"total_steps": 4})),),
                decision={"action": "investigate", "rationale": "configuration incomplete"},
            ),
            ScriptedTurn(
                calls=(ScriptedCall("submit", sft_plan()),),
                decision={"action": "improve_model", "rationale": "configuration resolved"},
            ),
        )
    )
    return ImproverCampaign(
        backend=ImproverToolBackend(
            run_id="scenario-invalid-configuration",
            observation_source=FixtureObservationSource(valid_observation()),
            catalog=fixture_sft_catalog(),
            jobs=FixtureJobStore(ScriptedJob(outcome="improved")),
            journal_dir=journal,
            budget=campaign_budget(),
        ),
        runtime=runtime,
    )


def scenario_tool_failure(journal: Path) -> ImproverCampaign:
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", sft_plan()),
                    ScriptedCall("status", {"job_id": "job-1"}),
                ),
                decision={
                    "action": "retain",
                    "rationale": "job store unreachable; keep incumbent and stop",
                    "evidence_refs": [],
                },
            ),
        )
    )
    return ImproverCampaign(
        backend=ImproverToolBackend(
            run_id="scenario-tool-failure",
            observation_source=FixtureObservationSource(valid_observation()),
            catalog=fixture_sft_catalog(),
            jobs=FixtureJobStore(status_error="fixture job store unreachable"),
            journal_dir=journal,
            budget=campaign_budget(),
        ),
        runtime=runtime,
    )


def scenario_budget_exhaustion(journal: Path) -> ImproverCampaign:
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", sft_plan()),
                    ScriptedCall("status", {"job_id": "job-1"}),
                ),
                decision={"action": "improve_model", "rationale": "single funded attempt"},
            ),
        )
    )
    return ImproverCampaign(
        backend=ImproverToolBackend(
            run_id="scenario-budget-exhaustion",
            observation_source=FixtureObservationSource(valid_observation()),
            catalog=fixture_sft_catalog(),
            jobs=FixtureJobStore(
                ScriptedJob(outcome="improved", effective_version_id="version-improved")
            ),
            journal_dir=journal,
            budget=campaign_budget(improver_calls=1, target_measurements=1, training_steps=8),
        ),
        runtime=runtime,
    )


def scenario_plan_revision(journal: Path) -> ImproverCampaign:
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(ScriptedCall("submit", sft_plan(total_steps=4)),),
                decision={"action": "improve_model", "rationale": "first attempt"},
            ),
            ScriptedTurn(
                calls=(
                    ScriptedCall("status", {"job_id": "job-1"}),
                    ScriptedCall("submit", sft_plan(total_steps=8)),
                ),
                decision={"action": "improve_model", "rationale": "revised training steps"},
            ),
            ScriptedTurn(
                calls=(ScriptedCall("status", {"job_id": "job-2"}),),
                decision={"action": "retain", "rationale": "still no improvement"},
            ),
        )
    )
    return ImproverCampaign(
        backend=ImproverToolBackend(
            run_id="scenario-plan-revision",
            observation_source=FixtureObservationSource(valid_observation()),
            catalog=fixture_sft_catalog(),
            jobs=FixtureJobStore(
                ScriptedJob(outcome="no_improvement"),
                ScriptedJob(outcome="no_improvement"),
            ),
            journal_dir=journal,
            budget=campaign_budget(),
        ),
        runtime=runtime,
    )


SCENARIOS = (
    ("insufficient-evidence", scenario_insufficient_evidence),
    ("invalid-configuration", scenario_invalid_configuration),
    ("tool-failure", scenario_tool_failure),
    ("budget-exhaustion", scenario_budget_exhaustion),
    ("plan-revision", scenario_plan_revision),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/improver-fixture"))
    args = parser.parse_args()
    journal_root = args.output / "journal"
    print(
        "improver agent fixture walkthrough — controlled execution fixtures; "
        "the model is scripted, results are fixture results"
    )
    for name, builder in SCENARIOS:
        campaign = builder(journal_root)
        state = campaign.run()
        recovered = replay_campaign(journal_root, f"scenario-{name}")
        print(f"\n== scenario {name} ==")
        print(f"terminal decision: {state.terminal or recovered.get('terminal')}")
        print(f"turns: {state.turns} | incumbent: {campaign.backend.incumbent_version}")
        for decision in state.decisions:
            print(f"  decision [{decision['action']}]: {decision['rationale'][:90]}")


if __name__ == "__main__":
    main()

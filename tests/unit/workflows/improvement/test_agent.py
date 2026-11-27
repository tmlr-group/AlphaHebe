"""Improver agent scenarios: the five required failure/decision paths (issue #9).

Every scenario drives the same contract-enforcing tool backend a live
GPT-5.6 + Pi session would use; only the model is scripted (fixture results).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from alphahebe.optimization.control.improvement.contracts import (
    ExecutionReference,
    ImprovementBudget,
    Observation,
)
from alphahebe.optimization.control.improvement.tools import ImproverToolBackend, ToolServer
from alphahebe.workflows.improvement import ImproverCampaign, replay_campaign
from tests.fixtures.legacy_examples.workflows.fixtures import (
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
        executions=(
            ExecutionReference(
                execution_id="execution-fixture-1",
                kind="measurement",
                status="complete",
            ),
        ),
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


def sft_plan_payload(total_steps: int = 4, **overrides) -> dict:
    payload = {
        "action": "improve_model",
        "parent_version_id": "version-baseline",
        "method": "sft",
        "rationale": "fixture diagnosis cites execution-fixture-1",
        "evidence_refs": ["execution-fixture-1"],
        "configuration": {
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
        "validation": {"measurement": "dev_exact_match", "criteria": {"compare": "baseline"}},
    }
    payload.update(overrides)
    return payload


def build_campaign(
    tmp_path: Path,
    runtime: ScriptedRuntime,
    *script: ScriptedJob,
    observation: Observation | None = None,
    budget: ImprovementBudget | None = None,
    status_error: str | None = None,
) -> ImproverCampaign:
    backend = ImproverToolBackend(
        run_id="run-fixture",
        observation_source=FixtureObservationSource(observation or valid_observation()),
        catalog=fixture_sft_catalog(),
        jobs=FixtureJobStore(*script, status_error=status_error),
        journal_dir=tmp_path,
        budget=budget
        or ImprovementBudget(
            improver_calls=4, wall_seconds=3600.0, target_measurements=4, training_steps=64
        ),
    )
    return ImproverCampaign(backend=backend, runtime=runtime, max_turns=4)


def submitted_payloads(runtime: ScriptedRuntime) -> list[dict]:
    return [
        call
        for call in runtime.transcript
        if call["tool"] == "submit" and isinstance(call["result"], dict)
    ]


def test_insufficient_evidence_investigates_instead_of_training(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(ScriptedCall("observe", {}), ScriptedCall("submit", sft_plan_payload())),
                decision={
                    "action": "investigate",
                    "rationale": "measurement crashed; no trajectory evidence exists",
                    "evidence_refs": [],
                },
            ),
        )
    )
    campaign = build_campaign(tmp_path, runtime, observation=invalid_observation())
    state = campaign.run()
    assert state.terminal == "stop"
    submit_results = submitted_payloads(runtime)
    assert submit_results and submit_results[0]["result"]["error"]["kind"] == "invalid_submission"
    journal = campaign.backend.entries()
    assert not [e for e in journal if e.kind == "submission_accepted"]
    assert [e for e in journal if e.kind == "submission_rejected"]
    decisions = [e.payload["action"] for e in journal if e.kind == "decision"]
    assert decisions[0] == "investigate"


def test_invalid_configuration_is_rejected_then_revised(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall(
                        "submit",
                        sft_plan_payload(configuration={"total_steps": 4}),
                    ),
                ),
                decision={"action": "investigate", "rationale": "revise first"},
            ),
            ScriptedTurn(
                calls=(ScriptedCall("submit", sft_plan_payload()),),
                decision={"action": "improve_model", "rationale": "resolved config"},
            ),
        )
    )
    campaign = build_campaign(tmp_path, runtime, ScriptedJob(outcome="improved"))
    campaign.run()
    first, second = submitted_payloads(runtime)
    assert first["result"]["error"]["kind"] == "invalid_submission"
    assert "schema-required keys" in first["result"]["error"]["message"]
    assert second["result"].get("job_id")
    kinds = [e.kind for e in campaign.backend.entries()]
    assert "submission_rejected" in kinds and "submission_accepted" in kinds


def test_tool_failure_stays_an_explicit_error(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", sft_plan_payload()),
                    ScriptedCall("status", {"job_id": "job-fixture"}),
                ),
                decision={
                    "action": "retain",
                    "rationale": "job store unreachable; keep incumbent and stop",
                    "evidence_refs": [],
                },
            ),
        )
    )
    campaign = build_campaign(
        tmp_path,
        runtime,
        ScriptedJob(outcome="improved"),
        status_error="fixture job store unreachable",
    )
    campaign.run()
    status_results = [c for c in runtime.transcript if c["tool"] == "status"]
    assert status_results[0]["result"]["error"]["kind"] == "tool_failure"
    decisions = [e.payload for e in campaign.backend.entries() if e.kind == "decision"]
    assert decisions[0]["action"] == "retain"
    kinds = [e.kind for e in campaign.backend.entries()]
    assert "status_served" not in kinds  # the failed poll stayed an error, not evidence


def test_budget_exhaustion_retains_incumbent(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", sft_plan_payload()),
                    ScriptedCall("status", {"job_id": "job-fixture"}),
                ),
                decision={"action": "improve_model", "rationale": "submitted"},
            ),
        )
    )
    campaign = build_campaign(
        tmp_path,
        runtime,
        ScriptedJob(outcome="improved", effective_version_id="version-improved"),
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=3600.0, target_measurements=1, training_steps=8
        ),
    )
    campaign.run()
    assert campaign.backend.incumbent_version == "version-improved"
    decisions = [e.payload for e in campaign.backend.entries() if e.kind == "decision"]
    assert decisions[-1]["action"] == "retain"
    assert "budget" in decisions[-1]["rationale"]


def test_plan_revision_after_no_improvement(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(ScriptedCall("submit", sft_plan_payload(total_steps=4)),),
                decision={"action": "improve_model", "rationale": "first attempt"},
            ),
            ScriptedTurn(
                calls=(
                    ScriptedCall("status", {"job_id": "job-1"}),
                    ScriptedCall("submit", sft_plan_payload(total_steps=8)),
                ),
                decision={"action": "improve_model", "rationale": "revised steps upward"},
            ),
            ScriptedTurn(
                calls=(ScriptedCall("status", {"job_id": "job-2"}),),
                decision={"action": "retain", "rationale": "still no improvement"},
            ),
        )
    )
    campaign = build_campaign(
        tmp_path,
        runtime,
        ScriptedJob(outcome="no_improvement"),
        ScriptedJob(outcome="no_improvement"),
    )
    campaign.run()
    accepted = [e.payload for e in campaign.backend.entries() if e.kind == "submission_accepted"]
    assert len(accepted) == 2
    assert accepted[0]["request_digest"] != accepted[1]["request_digest"]


def test_duplicate_submission_reconciles_by_request_digest(tmp_path):
    payload = sft_plan_payload()
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", payload),
                    ScriptedCall("submit", dict(payload, rationale="regenerated after restart")),
                ),
                decision={"action": "improve_model", "rationale": "submitted twice"},
            ),
        )
    )
    campaign = build_campaign(tmp_path, runtime, ScriptedJob(outcome="improved"))
    campaign.run()
    first, second = submitted_payloads(runtime)
    assert first["result"]["job_id"] == second["result"]["job_id"]
    kinds = [e.kind for e in campaign.backend.entries()]
    assert "duplicate_submission" in kinds


def test_journal_replay_recovers_state(tmp_path):
    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(
                    ScriptedCall("submit", sft_plan_payload()),
                    ScriptedCall("status", {"job_id": "job-fixture"}),
                ),
                decision={"action": "improve_model", "rationale": "submitted"},
            ),
        )
    )
    campaign = build_campaign(
        tmp_path, runtime, ScriptedJob(outcome="improved", effective_version_id="version-v2")
    )
    campaign.run()
    recovered = replay_campaign(tmp_path, "run-fixture")
    assert recovered["incumbent_version"] == "version-v2"
    assert len(recovered["jobs"]) == 1
    assert recovered["decisions"][0]["action"] == "improve_model"


def test_tool_server_http_transport(tmp_path):
    backend = ImproverToolBackend(
        run_id="run-fixture",
        observation_source=FixtureObservationSource(valid_observation()),
        catalog=fixture_sft_catalog(),
        jobs=FixtureJobStore(),
        journal_dir=tmp_path,
        budget=ImprovementBudget(improver_calls=2, wall_seconds=600.0, target_measurements=2),
    )
    server = ToolServer(backend=backend, session_token="secret-token")
    port = server.start()
    try:
        base = f"http://127.0.0.1:{port}"

        def post(path: str, body: dict, token: str = "secret-token"):
            request = urllib.request.Request(
                base + path,
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "X-Improver-Session": token},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)

        result = post("/tool/observe", {})
        assert result["ok"] and result["result"]["target_version_id"] == "version-baseline"
        with pytest.raises(urllib.error.HTTPError) as denied:
            post("/tool/observe", {}, token="wrong")
        assert denied.value.code == 403
        result = post("/tool/capabilities", {})
        assert result["ok"] and result["result"]["capabilities"][0]["method"] == "sft"
        result = post("/tool/submit", sft_plan_payload())
        assert result["ok"] and result["result"]["status"] == "running"
        result = post("/tool/unknown", {})
        assert result["ok"] is False and result["error"]["kind"] == "unknown_tool"
    finally:
        server.stop()

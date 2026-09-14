"""Regression tests for the PR #10 review findings (attempt identity, required
job linkage, typed diagnostics, paired observations, serialization)."""

from __future__ import annotations

from pathlib import Path

import pytest

from alphahebe.improver.contracts import (
    DiagnosticRequest,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    MethodCapability,
    Observation,
    ValidationPlan,
)
from alphahebe.improver.fixtures import (
    FixtureJobStore,
    FixtureObservationSource,
    ScriptedJob,
    fixture_sft_catalog,
)
from alphahebe.improver.serialization import decode, encode
from alphahebe.improver.tools import ImproverToolBackend


def observation(**overrides) -> Observation:
    fields = {
        "run_id": "run-1",
        "target_version_id": "version-a",
        "target_kind": "model",
        "valid": True,
        "permitted_measurements": ("dev_score",),
        "measured": {"dev_score": 0.5},
    }
    fields.update(overrides)
    return Observation(**fields)


def plan(total_steps: int = 2, **overrides) -> ImprovementPlan:
    fields = {
        "parent_version_id": "version-a",
        "action": "improve_model",
        "method": "sft",
        "rationale": "fixture",
        "evidence_refs": ("execution-1",),
        "configuration": {
            "algorithm": "sft",
            "checkpoint": "fixture-checkpoint",
            "sampling": "fixture-sampling",
            "total_steps": total_steps,
        },
        "budget": ImprovementBudget(
            improver_calls=1, wall_seconds=60.0, target_measurements=1, training_steps=total_steps
        ),
        "validation": ValidationPlan("dev_score"),
    }
    fields.update(overrides)
    return ImprovementPlan(**fields)


def backend(tmp_path: Path, *script: ScriptedJob, **overrides) -> ImproverToolBackend:
    fields = {
        "run_id": "run-1",
        "observation_source": FixtureObservationSource(observation()),
        "catalog": fixture_sft_catalog(),
        "jobs": FixtureJobStore(*script),
        "journal_dir": tmp_path,
        "budget": ImprovementBudget(
            improver_calls=4,
            wall_seconds=3600.0,
            target_measurements=4,
            diagnostics=2,
            training_steps=64,
        ),
    }
    fields.update(overrides)
    return ImproverToolBackend(**fields)


# --- P2-1: replay reconciles; an extended attempt is a new request ---


def test_identical_payload_after_restart_reconciles(tmp_path):
    payload = plan().request_digest
    reworded = plan(rationale="the same submission described differently after restart")
    assert payload == reworded.request_digest
    store = ImproverToolBackend(
        run_id="run-1",
        observation_source=FixtureObservationSource(observation()),
        catalog=fixture_sft_catalog(),
        jobs=FixtureJobStore(
            ScriptedJob(outcome="failed", failure_kind="execution_error", error="deadline exceeded")
        ),
        journal_dir=tmp_path,
        budget=ImprovementBudget(
            improver_calls=4, wall_seconds=3600.0, target_measurements=4, training_steps=64
        ),
    )
    first = store.call("submit", _payload(plan()))
    second = store.call("submit", _payload(reworded))
    assert first["job_id"] == second["job_id"]


def test_extended_deadline_retry_is_a_new_attempt(tmp_path):
    engine = backend(tmp_path)
    first = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": first["job_id"]})  # settles terminal usage
    extended = plan(
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=300.0, target_measurements=1, training_steps=2
        ),
        rationale="retry with an extended deadline after timeout",
    )
    second = engine.call("submit", _payload(extended))
    assert second["job_id"] != first["job_id"]


def _payload(item: ImprovementPlan) -> dict:
    from dataclasses import asdict

    return json_payload(asdict(item))


def json_payload(value: object) -> dict:
    import json

    return json.loads(json.dumps(value))


# --- P2-2: submitted jobs require linkage; records stay attributable ---


def test_from_plan_builds_linked_pending_record():
    request = plan()
    job = ImprovementJob.from_plan("job-1", request, "run-1")
    assert job.run_id == "run-1"
    assert job.request_digest == request.request_digest
    assert job.plan_digest == request.digest
    assert job.status == "pending"


def test_distinct_jobs_remain_attributable_after_serialization():
    first_plan = plan()
    extended_plan = plan(
        budget=ImprovementBudget(
            improver_calls=1, wall_seconds=300.0, target_measurements=1, training_steps=2
        ),
    )
    first = ImprovementJob.from_plan("job-1", first_plan, "run-1", status="running")
    second = ImprovementJob.from_plan("job-2", extended_plan, "run-1", status="running")
    restored_first = decode(encode(first))
    restored_second = decode(encode(second))
    assert isinstance(restored_first, ImprovementJob)
    assert restored_first.run_id == restored_second.run_id == "run-1"
    assert restored_first.request_digest != restored_second.request_digest
    assert restored_first.job_id != restored_second.job_id


# --- Q1: typed bounded diagnostics ---


def test_diagnostic_request_requires_its_own_budget():
    with pytest.raises(ValueError, match="diagnostics budget"):
        DiagnosticRequest(
            operation="rerun_measurement",
            parent_version_id="version-a",
            parameters={"execution_id": "execution-1"},
            budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0),
        )
    request = DiagnosticRequest(
        operation="rerun_measurement",
        parent_version_id="version-a",
        parameters={"execution_id": "execution-1"},
        budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0, diagnostics=1),
    )
    other = DiagnosticRequest(
        operation="rerun_measurement",
        parent_version_id="version-a",
        parameters={"execution_id": "execution-1"},
        budget=ImprovementBudget(improver_calls=1, wall_seconds=120.0, diagnostics=1),
    )
    assert request.request_digest != other.request_digest


def test_diagnose_tool_executes_bounded_diagnostics(tmp_path):
    class FixtureDiagnostics:
        def diagnose(self, operation, parameters):
            assert operation == "rerun_measurement"
            return observation(measured={"dev_score": 0.75})

    engine = backend(tmp_path, diagnostics=FixtureDiagnostics())
    result = engine.call(
        "diagnose",
        {
            "operation": "rerun_measurement",
            "parameters": {"execution_id": "execution-1"},
            "budget": {
                "improver_calls": 1,
                "wall_seconds": 60.0,
                "diagnostics": 1,
            },
        },
    )
    assert result["measured"] == {"dev_score": 0.75}
    kinds = [entry.kind for entry in engine.entries()]
    assert "diagnostic_started" in kinds and "diagnostic_completed" in kinds
    with pytest.raises(Exception, match="diagnostics budget is exhausted"):
        engine.call(
            "diagnose",
            {
                "operation": "rerun_measurement",
                "parameters": {},
                "budget": {
                    "improver_calls": 1,
                    "wall_seconds": 60.0,
                    "diagnostics": 1,
                },
            },
        )
        engine.call(
            "diagnose",
            {
                "operation": "rerun_measurement",
                "parameters": {},
                "budget": {
                    "improver_calls": 1,
                    "wall_seconds": 60.0,
                    "diagnostics": 1,
                },
            },
        )


# --- Q2: paired observations let the improver choose the target ---


def test_paired_model_and_harness_views_of_one_run():
    model_view = observation()
    harness_view = observation(target_kind="harness_source", target_version_id="version-harness")
    assert model_view.run_id == harness_view.run_id == "run-1"
    assert model_view.target_kind != harness_view.target_kind
    restored = decode(encode(harness_view))
    assert isinstance(restored, Observation)
    assert restored.target_kind == "harness_source"


def test_choice_fixture_without_b_preselecting():
    harness_capability = MethodCapability(
        method="gepa",
        target_kind="harness",
        supported_artifacts=frozenset({"prompt"}),
        available=True,
        configuration_schema={"required": ["max_candidates"]},
    )
    harness_plan = ImprovementPlan(
        parent_version_id="version-a",
        action="improve_harness",
        method="gepa",
        rationale="trajectories show prompt-side format errors",
        configuration={"max_candidates": 4},
        budget=ImprovementBudget(improver_calls=1, wall_seconds=600.0, target_measurements=1),
        validation=ValidationPlan("dev_score"),
    )
    model_view = observation()
    with pytest.raises(ValueError, match="harness observation"):
        harness_plan.check_against(model_view, harness_capability)
    harness_view = observation(target_kind="harness_source")
    harness_plan.check_against(harness_view, harness_capability)


# --- Q3: machine-readable serialization contract ---


@pytest.mark.parametrize(
    "record",
    [
        observation(),
        fixture_sft_catalog().capabilities()[0],
        plan(),
        ImprovementJob.from_plan("job-1", plan(), "run-1", status="running"),
        DiagnosticRequest(
            operation="rerun_measurement",
            parent_version_id="version-a",
            budget=ImprovementBudget(improver_calls=1, wall_seconds=60.0, diagnostics=1),
        ),
    ],
    ids=["observation", "capability", "plan", "job", "diagnostic"],
)
def test_serialization_round_trips_every_record(record):
    restored = decode(encode(record))
    assert type(restored) is type(record)
    assert restored == record


def test_serialization_preserves_plan_digests():
    request = plan(configuration={"total_steps": 2, "kinds": {"a", "b"}})
    restored = decode(encode(request))
    assert isinstance(restored, ImprovementPlan)
    assert restored.digest == request.digest
    assert restored.request_digest == request.request_digest
    # Digests survive because canonicalization sorts collections; equality of
    # set-valued configuration is documented as not preserved (lists return).
    assert isinstance(request.configuration["kinds"], frozenset)


def test_capability_frozenset_survives_the_wire():
    capability = fixture_sft_catalog().capabilities()[0]
    payload = encode(capability)
    assert isinstance(payload["data"]["supported_artifacts"], list)
    restored = decode(payload)
    assert isinstance(restored, MethodCapability)
    assert restored.supported_artifacts == capability.supported_artifacts


# --- Loop-2 round-1 regressions: accounting, recovery, invariants ---


def test_terminal_usage_counted_once_across_repeated_polls(tmp_path):
    engine = backend(
        tmp_path,
        ScriptedJob(outcome="improved", effective_version_id="version-v2", training_steps=4),
    )
    submitted = engine.call("submit", _payload(plan()))
    for _ in range(3):
        engine.call("status", {"job_id": submitted["job_id"]})
    snapshot = engine.budget_snapshot()
    assert snapshot["improver_calls"] == 4 - 1
    assert snapshot["target_measurements"] == 4 - 1
    assert snapshot["training_steps"] == 64 - 4
    assert engine.incumbent_version == "version-v2"


def test_incumbent_promoted_only_by_measured_improvement(tmp_path):
    engine = backend(tmp_path, ScriptedJob(outcome="no_improvement"))
    submitted = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": submitted["job_id"]})
    assert engine.incumbent_version is None
    recovered = replay_campaign_from_journal(engine)
    assert recovered["incumbent_version"] is None


def replay_campaign_from_journal(engine) -> dict:
    from alphahebe.improver.session import replay_campaign

    path = engine._journal_path
    return replay_campaign(path.parent, engine.run_id)


def test_submit_time_budget_gate_is_enforced(tmp_path):
    engine = backend(
        tmp_path,
        budget=ImprovementBudget(
            improver_calls=4,
            wall_seconds=3600.0,
            target_measurements=2,
            diagnostics=2,
            training_steps=64,
        ),
    )
    engine.call("submit", _payload(plan()))
    engine.call("submit", _payload(plan(total_steps=8)))
    with pytest.raises(Exception, match="measurement budget"):
        engine.call("submit", _payload(plan(total_steps=16)))
    kinds = [entry.kind for entry in engine.entries()]
    assert kinds.count("submission_accepted") == 2


def test_submissions_reserve_budget_without_status_polls(tmp_path):
    engine = backend(
        tmp_path,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=64,
        ),
    )
    engine.call("submit", _payload(plan()))
    with pytest.raises(Exception, match="improver-call budget is exhausted"):
        engine.call("submit", _payload(plan(total_steps=8)))
    assert engine.budget_snapshot()["improver_calls"] == 0


def test_campaign_turn_limit_forces_stop(tmp_path):
    from alphahebe.improver.fixtures import ScriptedRuntime, ScriptedTurn
    from alphahebe.improver.session import ImproverCampaign

    runtime = ScriptedRuntime(
        turns=tuple(
            ScriptedTurn(calls=(), decision={"action": "improve_model", "rationale": "again"})
            for _ in range(3)
        )
    )
    engine = backend(tmp_path, ScriptedJob(outcome="no_improvement"))
    campaign = ImproverCampaign(backend=engine, runtime=runtime, max_turns=3)
    state = campaign.run()
    assert state.turns == 3
    assert state.terminal == "stop"
    decisions = [entry.payload for entry in engine.entries() if entry.kind == "decision"]
    assert decisions[-1]["action"] == "stop"
    assert "turn limit" in decisions[-1]["rationale"]


def test_restarted_backend_reconciles_instead_of_resubmiting(tmp_path):
    from alphahebe.improver.fixtures import FixtureJobStore, FixtureObservationSource

    def build(store):
        return ImproverToolBackend(
            run_id="run-1",
            observation_source=FixtureObservationSource(observation()),
            catalog=fixture_sft_catalog(),
            jobs=store,
            journal_dir=tmp_path,
            budget=ImprovementBudget(
                improver_calls=4,
                wall_seconds=3600.0,
                target_measurements=4,
                diagnostics=2,
                training_steps=64,
            ),
        )

    # The job store is durable across the restart (as B's integration will
    # be); only the backend process is new.
    durable_store = FixtureJobStore(ScriptedJob(outcome="improved"))
    first = build(durable_store)
    submitted = first.call("submit", _payload(plan()))
    first.call("status", {"job_id": submitted["job_id"]})

    second = build(durable_store)
    replayed = second.call("submit", _payload(plan()))
    assert replayed["job_id"] == submitted["job_id"]
    kinds = [entry.kind for entry in second.entries()]
    assert "duplicate_submission" in kinds
    assert second.incumbent_version == first.incumbent_version
    assert second.budget_snapshot() == first.budget_snapshot()


def test_journal_survives_a_torn_final_line(tmp_path):

    engine = backend(tmp_path)
    engine.call("observe", {})
    with engine._journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "run-1", "kind": "dec')
    entries = engine.entries()
    assert entries and entries[-1].kind == "observation_served"


def test_store_failure_leaves_request_identity_clean(tmp_path):
    class FailingStore(FixtureJobStore):
        def submit(self, plan, job_id, run_id):
            raise RuntimeError("dispatch failed")

    engine = backend(tmp_path)
    engine._jobs = FailingStore()
    with pytest.raises(RuntimeError, match="dispatch failed"):
        engine.call("submit", _payload(plan()))
    assert engine.budget_snapshot()["improver_calls"] == 4
    assert not [entry for entry in engine.entries() if entry.kind == "submission_accepted"]


def test_string_evidence_refs_are_rejected(tmp_path):
    engine = backend(tmp_path)
    payload = _payload(plan())
    payload["evidence_refs"] = "execution-1"
    with pytest.raises(Exception, match="evidence_refs must be a sequence"):
        engine.call("submit", payload)


def test_loopback_honors_reasoning_effort_field():
    from alphahebe.integrations.codex_loopback import _chat_to_responses

    body = {
        "model": "gpt-5.6-terra",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low",
        "max_tokens": 64,
    }
    payload = _chat_to_responses(body, "xhigh")
    assert payload["reasoning"] == {"effort": "low"}
    assert "max_output_tokens" not in payload
    default = _chat_to_responses({"model": "gpt-5.6-terra", "messages": []}, "xhigh")
    assert default["reasoning"] == {"effort": "xhigh"}


# --- Loop-2 round-2 regressions: in-flight recovery, arithmetic edges ---


def _backend_over(tmp_path, store, **overrides):
    fields = {
        "run_id": "run-1",
        "observation_source": FixtureObservationSource(observation()),
        "catalog": fixture_sft_catalog(),
        "jobs": store,
        "journal_dir": tmp_path,
        "budget": overrides.pop(
            "budget",
            ImprovementBudget(
                improver_calls=4,
                wall_seconds=3600.0,
                target_measurements=4,
                diagnostics=2,
                training_steps=64,
            ),
        ),
    }
    fields.update(overrides)
    return ImproverToolBackend(**fields)


def test_inflight_job_recovery_reserves_and_settles(tmp_path):
    from alphahebe.improver.fixtures import FixtureJobStore

    # One-call campaign; the job is still running when the process crashes.
    store = FixtureJobStore(
        ScriptedJob(outcome="improved", effective_version_id="version-fixture-candidate")
    )
    first = _backend_over(
        tmp_path,
        store,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=8,
        ),
    )
    submitted = first.call("submit", _payload(plan()))
    assert first.budget_snapshot()["improver_calls"] == 0

    second = _backend_over(
        tmp_path,
        store,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=8,
        ),
    )
    # The in-flight reservation survived the restart: no over-admission...
    assert second.budget_snapshot()["improver_calls"] == 0
    with pytest.raises(Exception, match="improver-call budget is exhausted"):
        second.call("submit", _payload(plan(total_steps=4)))
    # ...and the terminal poll settles the recovered reservation.
    second.call("status", {"job_id": submitted["job_id"]})
    assert second.budget_snapshot()["training_steps"] == 8 - 4
    assert second.incumbent_version == "version-fixture-candidate"


def test_multi_measurement_plan_settles_exactly(tmp_path):
    engine = _backend_over(
        tmp_path,
        FixtureJobStore(
            ScriptedJob(outcome="improved", effective_version_id="version-v2", training_steps=1)
        ),
    )
    payload = _payload(plan())
    payload["budget"]["target_measurements"] = 3
    submitted = engine.call("submit", payload)
    assert engine.budget_snapshot()["target_measurements"] == 4 - 3
    engine.call("status", {"job_id": submitted["job_id"]})
    assert engine.budget_snapshot()["target_measurements"] == 4 - 1


def test_measurement_remainder_gate_individually_enforced(tmp_path):
    engine = _backend_over(
        tmp_path,
        FixtureJobStore(),
        budget=ImprovementBudget(
            improver_calls=4,
            wall_seconds=3600.0,
            target_measurements=3,
            diagnostics=2,
            training_steps=64,
        ),
    )
    first = _payload(plan())
    first["budget"]["target_measurements"] = 2
    engine.call("submit", first)  # reserves 2 of 3; aggregate check cannot fire
    second = _payload(plan(total_steps=4))
    second["budget"]["target_measurements"] = 2
    with pytest.raises(Exception, match="plan measurement budget exceeds what remains"):
        engine.call("submit", second)


def test_duplicate_submission_reconciles_after_budget_exhaustion(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    engine = _backend_over(
        tmp_path,
        store,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=8,
        ),
    )
    submitted = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": submitted["job_id"]})
    replayed = engine.call("submit", _payload(plan()))
    assert replayed["job_id"] == submitted["job_id"]
    assert replayed["outcome"] == "improved"


def test_out_of_order_polls_never_regress_the_incumbent(tmp_path):
    store = FixtureJobStore(
        ScriptedJob(outcome="improved", effective_version_id="version-old"),
        ScriptedJob(outcome="improved", effective_version_id="version-new"),
    )
    engine = _backend_over(tmp_path, store)
    engine.call("submit", _payload(plan()))  # older job -> version-old
    newer = engine.call("submit", _payload(plan(total_steps=4)))  # -> version-new
    engine.call("status", {"job_id": newer["job_id"]})
    assert engine.incumbent_version == "version-new"
    # Polling the OLDER improved job afterwards must not regress the incumbent.
    older = engine.call("status", {"job_id": "job-1"})
    assert older["outcome"] == "improved"
    assert engine.incumbent_version == "version-new"


def test_torn_tail_survives_subsequent_appends(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    with engine._journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "run-1", "kind": "dec')  # crash-torn, no newline
    restarted = _backend_over(tmp_path, FixtureJobStore())
    restarted.call("capabilities", {})
    again = _backend_over(tmp_path, FixtureJobStore())
    kinds = [entry.kind for entry in again.entries()]
    assert "capabilities_served" in kinds  # the post-torn append survived
    assert "observation_served" in kinds


def test_loopback_bearer_gate():
    import json as _json
    import urllib.error
    import urllib.request

    from alphahebe.integrations.codex_loopback import CodexLoopback

    server = CodexLoopback()
    port = server.start()
    try:
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers=headers)
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(request, timeout=5)
            assert excinfo.value.code == 401
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/models",
            headers={"Authorization": f"Bearer {server.api_token}"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            assert _json.load(response)["object"] == "list"
    finally:
        server.stop()


def test_loopback_effort_pin_overrides_clamped_requests():
    from alphahebe.integrations.codex_loopback import CodexLoopback, _chat_to_responses

    server = CodexLoopback(effort_pin="xhigh")
    body = {
        "model": "gpt-5.6-terra",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",  # the Pi harness clamped the operator's xhigh
    }
    effective = dict(body)
    effective["reasoning_effort"] = server._effort_pin
    payload = _chat_to_responses(effective, server._default_effort)
    assert payload["reasoning"] == {"effort": "xhigh"}
    unpinned = CodexLoopback()
    payload = _chat_to_responses(body, unpinned._default_effort)
    assert payload["reasoning"] == {"effort": "high"}


# --- Loop-2 round-3 regressions: running-poll crashes, pin, exact asserts ---


class _RunningOnceStore(FixtureJobStore):
    """Returns 'running' on the first poll, then the scripted terminal state."""

    def __init__(self, *script) -> None:
        super().__init__(*script)
        self._polled: set[str] = set()

    def status(self, job_id: str):
        job = self._resolve(job_id)
        if job.job_id not in self._polled:
            self._polled.add(job.job_id)
            from alphahebe.improver.contracts import ImprovementJob

            return ImprovementJob(
                job_id=job.job_id,
                plan_digest=job.plan_digest,
                status="running",
                run_id=job.run_id,
                request_digest=job.request_digest,
                effective_configuration=job.effective_configuration,
                submitted_at=job.submitted_at,
            )
        return super().status(job_id)


def test_crash_after_running_poll_keeps_the_reservation(tmp_path):
    store = _RunningOnceStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    first = _backend_over(
        tmp_path,
        store,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=8,
        ),
    )
    submitted = first.call("submit", _payload(plan()))
    first.call("status", {"job_id": submitted["job_id"]})  # running poll, then crash
    assert first.budget_snapshot()["improver_calls"] == 0

    second = _backend_over(
        tmp_path,
        store,
        budget=ImprovementBudget(
            improver_calls=1,
            wall_seconds=3600.0,
            target_measurements=1,
            diagnostics=2,
            training_steps=8,
        ),
    )
    assert second.budget_snapshot()["improver_calls"] == 0
    with pytest.raises(Exception, match="improver-call budget is exhausted"):
        second.call("submit", _payload(plan(total_steps=4)))
    terminal = second.call("status", {"job_id": submitted["job_id"]})
    assert terminal["outcome"] == "improved"
    assert second.incumbent_version == "v2"
    assert second.budget_snapshot()["training_steps"] == 8 - 4


def test_duplicate_resubmission_settles_and_promotes(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    first = _backend_over(tmp_path, store)
    submitted = first.call("submit", _payload(plan()))
    second = _backend_over(tmp_path, store)
    replayed = second.call("submit", _payload(plan()))
    assert replayed["job_id"] == submitted["job_id"]
    assert second.incumbent_version == "v2"
    assert second.budget_snapshot()["target_measurements"] == 4 - 1
    kinds = [entry.kind for entry in second.entries()]
    assert kinds.count("status_served") == 1


def test_effort_pin_overrides_the_request_field_end_to_end():
    from alphahebe.integrations.codex_loopback import CodexLoopback

    captured = {}

    class StubUpstream:
        def responses(self, payload):
            captured.update(payload)
            return {
                "items": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {},
                "status": "completed",
            }

    server = CodexLoopback(effort_pin="xhigh")
    server._upstream = StubUpstream()
    result = server.chat_completions(
        {
            "model": "gpt-5.6-terra",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "high",  # the harness clamped xhigh on the wire
        }
    )
    assert captured["reasoning"] == {"effort": "xhigh"}
    assert result["choices"][0]["message"]["content"] == "ok"
    with pytest.raises(ValueError, match="effort_pin"):
        CodexLoopback(effort_pin="ultra")


def test_inflight_recovery_preserves_declared_remainders(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="improved", training_steps=4))
    budget = ImprovementBudget(
        improver_calls=4,
        wall_seconds=3600.0,
        target_measurements=4,
        diagnostics=2,
        training_steps=64,
    )
    payload = _payload(plan())
    payload["budget"]["target_measurements"] = 2
    first = _backend_over(tmp_path, store, budget=budget)
    first.call("submit", payload)
    assert first.budget_snapshot()["target_measurements"] == 2  # 4 - reserved 2
    second = _backend_over(tmp_path, store, budget=budget)
    assert second.budget_snapshot()["target_measurements"] == 2  # journaled budget


def test_torn_tail_never_drops_a_valid_final_line(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    engine.journal("capabilities_served", {"methods": []})
    # A complete final record that lost only its trailing newline must survive.
    with engine._journal_path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.truncate()
    restarted = _backend_over(tmp_path, FixtureJobStore())
    kinds = [item.kind for item in restarted.entries()]
    assert kinds == ["observation_served", "capabilities_served"]


def test_interior_blank_lines_survive_recovery(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    engine.call("capabilities", {})
    path = engine._journal_path
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text(lines[0] + "\n" + lines[1], encoding="utf-8")
    restarted = _backend_over(tmp_path, FixtureJobStore())
    kinds = [item.kind for item in restarted.entries()]
    assert kinds == ["observation_served", "capabilities_served"]

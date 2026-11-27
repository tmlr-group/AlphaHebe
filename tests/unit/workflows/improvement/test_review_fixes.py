"""Regression tests for the PR #10 review findings (attempt identity, required
job linkage, typed diagnostics, paired observations, serialization)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from alphahebe.optimization.control.improvement.contracts import (
    DiagnosticRequest,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    MethodCapability,
    Observation,
    ValidationPlan,
)
from alphahebe.optimization.control.improvement.serialization import decode, encode
from alphahebe.optimization.control.improvement.tools import (
    ImproverToolBackend,
    ToolServer,
    parse_journal,
)
from tests.fixtures.legacy_examples.workflows.fixtures import (
    FixtureJobStore,
    FixtureObservationSource,
    ScriptedJob,
    fixture_sft_catalog,
)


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
    from alphahebe.workflows.improvement import replay_campaign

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
    from alphahebe.workflows.improvement import ImproverCampaign
    from tests.fixtures.legacy_examples.workflows.fixtures import ScriptedRuntime, ScriptedTurn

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
    from tests.fixtures.legacy_examples.workflows.fixtures import (
        FixtureJobStore,
        FixtureObservationSource,
    )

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


def test_store_failure_keeps_request_for_explicit_reconciliation(tmp_path):
    class FailingStore(FixtureJobStore):
        def submit(self, plan, job_id, run_id):
            raise RuntimeError("dispatch failed")

    engine = backend(tmp_path)
    engine._jobs = FailingStore()
    with pytest.raises(RuntimeError, match="dispatch failed"):
        engine.call("submit", _payload(plan()))
    assert engine.budget_snapshot()["improver_calls"] == 3
    assert [entry for entry in engine.entries() if entry.kind == "submission_intent"]
    assert not [entry for entry in engine.entries() if entry.kind == "submission_accepted"]


def test_string_evidence_refs_are_rejected(tmp_path):
    engine = backend(tmp_path)
    payload = _payload(plan())
    payload["evidence_refs"] = "execution-1"
    with pytest.raises(Exception, match="evidence_refs must be a sequence"):
        engine.call("submit", payload)


def test_loopback_honors_reasoning_effort_field():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _chat_to_responses,
    )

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
    from tests.fixtures.legacy_examples.workflows.fixtures import FixtureJobStore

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
    original = engine._journal_path.read_bytes()
    with engine._journal_path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "run-1", "kind": "dec')  # crash-torn, no newline
    restarted = _backend_over(tmp_path, FixtureJobStore())
    assert engine._journal_path.read_bytes() == original
    restarted.call("capabilities", {})
    again = _backend_over(tmp_path, FixtureJobStore())
    kinds = [entry.kind for entry in again.entries()]
    assert "capabilities_served" in kinds  # the post-torn append survived
    assert "observation_served" in kinds


@pytest.mark.parametrize(
    ("tail", "error"),
    [(b'{"run_id":\n', json.JSONDecodeError), (b'{"run_id": "run-1"}\n', KeyError)],
)
def test_corrupt_terminated_record_refuses_recovery(tmp_path, tail, error):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    path = engine._journal_path
    corrupt = path.read_bytes() + tail
    path.write_bytes(corrupt)

    with pytest.raises(error):
        parse_journal(path)
    with pytest.raises(error):
        _backend_over(tmp_path, FixtureJobStore())
    assert path.read_bytes() == corrupt


def test_interrupted_tail_repair_preserves_journal(tmp_path, monkeypatch):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    path = engine._journal_path
    interrupted = path.read_bytes() + b'{"run_id":'
    path.write_bytes(interrupted)

    def interrupt_replace(*args, **kwargs):
        raise OSError("interrupted before journal replacement")

    with monkeypatch.context() as patch:
        patch.setattr(
            "alphahebe.optimization.control.improvement.tools.os.replace", interrupt_replace
        )
        with pytest.raises(OSError, match="interrupted before journal replacement"):
            _backend_over(tmp_path, FixtureJobStore())
    assert path.read_bytes() == interrupted
    restarted = _backend_over(tmp_path, FixtureJobStore())
    assert [entry.kind for entry in restarted.entries()] == [
        "campaign_budget",
        "observation_served",
    ]


def test_loopback_bearer_gate():
    import json as _json
    import urllib.error
    import urllib.request

    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import CodexLoopback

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
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        CodexLoopback,
        _chat_to_responses,
    )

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
            from alphahebe.optimization.control.improvement.contracts import ImprovementJob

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
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import CodexLoopback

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
    restarted.call("observe", {})
    kinds = [item.kind for item in restarted.entries()]
    assert kinds == [
        "campaign_budget",
        "observation_served",
        "capabilities_served",
        "observation_served",
    ]


def test_interior_blank_lines_survive_recovery(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    engine.call("capabilities", {})
    path = engine._journal_path
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text(lines[0] + "\n" + "".join(lines[1:]), encoding="utf-8")
    restarted = _backend_over(tmp_path, FixtureJobStore())
    kinds = [item.kind for item in restarted.entries()]
    assert kinds == ["campaign_budget", "observation_served", "capabilities_served"]


# --- Loop-2 round-4 regressions: race release, ordering, refunds, tolerance ---


def test_duplicate_path_never_releases_the_live_reservation(tmp_path):
    """The dedup path must not refund a reservation it never made.

    Two identical concurrent submissions serialize through the campaign
    lock; the loser takes the same raced branch exercised here sequentially,
    and its historical release() call refunded the winner's live reservation
    (budget over-admission). The lock makes the interleaving safe; this pins
    the branch's ledger behavior deterministically.
    """

    store = FixtureJobStore(ScriptedJob(outcome="no_improvement"))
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
    payload = _payload(plan())
    first = engine.call("submit", dict(payload))
    assert engine.budget_snapshot()["improver_calls"] == 0  # live reservation
    duplicate = engine.call("submit", dict(payload, rationale="regenerated"))
    assert duplicate["job_id"] == first["job_id"]
    # The duplicate poll settles the job (measured usage), never a refund of
    # an unmeasured call; with a running job the reservation must stand.
    snapshot = engine.budget_snapshot()
    assert snapshot["improver_calls"] in (0,)  # 1-call budget fully spent


def test_journal_order_matches_registration_order(tmp_path):
    store = FixtureJobStore(
        ScriptedJob(outcome="improved", effective_version_id="version-a"),
        ScriptedJob(outcome="improved", effective_version_id="version-b"),
    )
    engine = _backend_over(tmp_path, store)
    first = engine.call("submit", _payload(plan()))
    second = engine.call("submit", _payload(plan(total_steps=4)))
    engine.call("status", {"job_id": first["job_id"]})
    engine.call("status", {"job_id": second["job_id"]})
    assert engine.incumbent_version == "version-b"
    from alphahebe.workflows.improvement import replay_campaign

    recovered = replay_campaign(tmp_path, "run-1")
    assert recovered["incumbent_version"] == "version-b"


def test_failed_jobs_keep_the_attempt_consumed(tmp_path):
    store = FixtureJobStore(
        ScriptedJob(outcome="failed", failure_kind="execution_error", error="boom")
    )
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
    snapshot = engine.budget_snapshot()
    assert snapshot["improver_calls"] == 0  # the failed attempt was still spent
    assert snapshot["training_steps"] == 6  # usage is unmeasured: keep the reserved cap
    with pytest.raises(Exception, match="improver-call budget is exhausted"):
        engine.call("submit", _payload(plan(total_steps=4)))


def test_foreign_terminal_jobs_do_not_distort_the_ledger(tmp_path):
    # Two campaigns share one durable store; campaign two polls campaign
    # one's terminal job. It must observe the record without touching its
    # own ledger (no reservation exists for a foreign job).
    store = FixtureJobStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    owner = _backend_over(tmp_path, store)
    submitted = owner.call("submit", _payload(plan()))
    owner.call("status", {"job_id": submitted["job_id"]})

    other_dir = tmp_path / "other"
    other = _backend_over(other_dir, store)
    before = other.budget_snapshot()
    observed = other.call("status", {"job_id": submitted["job_id"]})
    assert observed["outcome"] == "improved"
    assert other.budget_snapshot() == before
    assert other.incumbent_version is None  # foreign jobs never promote here


def test_non_finite_decision_literals_do_not_crash_the_campaign(tmp_path):
    from alphahebe.workflows.improvement import ImproverCampaign
    from tests.fixtures.legacy_examples.workflows.fixtures import ScriptedRuntime, ScriptedTurn

    runtime = ScriptedRuntime(
        turns=(
            ScriptedTurn(
                calls=(),
                decision='{"action": "retain", "rationale": NaN, "evidence_refs": []}',
            ),
        )
    )
    runtime.turns[0].__dict__["decision"] = (
        '{"action": "retain", "rationale": NaN, "evidence_refs": []}'
    )

    class NanRuntime(ScriptedRuntime):
        def run_turn(self, instructions, tools, context):
            from alphahebe.workflows.improvement import TurnResult

            return TurnResult(
                final_text='{"action": "retain", "rationale": NaN, "evidence_refs": []}'
            )

    engine = _backend_over(tmp_path, FixtureJobStore())
    campaign = ImproverCampaign(backend=engine, runtime=NanRuntime(turns=()), max_turns=2)
    state = campaign.run()
    assert state.errors  # recorded, not crashed
    assert state.terminal == "stop"


def test_huge_int_wall_seconds_is_a_structured_rejection(tmp_path):
    from alphahebe.optimization.control.improvement.tools import ToolError

    engine = _backend_over(tmp_path, FixtureJobStore())
    payload = _payload(plan())
    payload["budget"]["wall_seconds"] = 10**400
    with pytest.raises(ToolError) as excinfo:
        engine.call("submit", payload)
    assert excinfo.value.kind == "invalid_arguments"


def test_valid_unterminated_line_is_normalized_for_future_appends(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.call("observe", {})
    with engine._journal_path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.truncate()  # valid record loses only its newline
    restarted = _backend_over(tmp_path, FixtureJobStore())
    restarted.call("capabilities", {})  # append after the crash
    again = _backend_over(tmp_path, FixtureJobStore())
    kinds = [item.kind for item in again.entries()]
    assert kinds == ["campaign_budget", "observation_served", "capabilities_served"]


def test_tool_list_authorities_stay_in_sync():
    from alphahebe.optimization.control.improvement.tools import TOOL_NAMES
    from tests.fixtures.legacy_examples.workflows._improver_demo.pi_podman import _TEMPLATE

    template = _TEMPLATE.read_text(encoding="utf-8")
    registered = set(re.findall(r'pi\.registerTool\(\{\s*name: "([a-z]+)"', template))
    assert registered == set(TOOL_NAMES)
    allowed = {
        item.strip(' "\n')
        for item in re.search(r"const ALLOWED_TOOLS = new Set\(\[(.*?)\]\)", template, re.S)
        .group(1)
        .split(",")
        if item.strip(' "\n')
    }
    assert allowed == set(TOOL_NAMES)


def test_tool_server_maps_internal_errors_to_structured_500(tmp_path):
    import json as _json
    import urllib.error
    import urllib.request

    class ExplodingStore(FixtureJobStore):
        def status(self, job_id):
            raise RuntimeError("store exploded")

    engine = _backend_over(tmp_path, ExplodingStore())
    server = ToolServer(backend=engine)
    port = server.start()
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/tool/status",
            data=_json.dumps({"job_id": "job-x"}).encode(),
            headers={
                "Content-Type": "application/json",
                "X-Improver-Session": server.session_token,
            },
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=5)
        assert excinfo.value.code == 500
        body = _json.loads(excinfo.value.read())
        assert body["error"]["kind"] == "internal_error"
    finally:
        server.stop()


# --- Loop-2 round-5 regressions: raced branch, foreign-then-own, diagnostics ---


class _OnceMissingIndex(dict):
    """A request index whose get() misses exactly once, forcing the raced path."""

    def __init__(self, target):
        super().__init__(target)
        self._missed = False

    def get(self, key, default=None):
        if not self._missed:
            self._missed = True
            return default
        return super().get(key, default)


def test_raced_branch_never_releases_the_winners_reservation(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="no_improvement"))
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
    payload = _payload(plan())
    first = engine.call("submit", dict(payload))
    assert engine.budget_snapshot()["improver_calls"] == 0  # winner reserved
    # Force the raced interleaving: outer lookup misses, inner re-check hits.
    engine._request_index = _OnceMissingIndex(engine._request_index)
    duplicate = engine.call("submit", dict(payload, rationale="regenerated"))
    assert duplicate["job_id"] == first["job_id"]
    snapshot = engine.budget_snapshot()
    assert snapshot["improver_calls"] == 0  # the loser refunded nothing
    assert snapshot["target_measurements"] == 0


def test_foreign_poll_then_own_submit_still_settles(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    owner = _backend_over(tmp_path, store)
    submitted = owner.call("submit", _payload(plan()))

    other_dir = tmp_path / "other"
    other = _backend_over(other_dir, store)
    other.call("status", {"job_id": submitted["job_id"]})  # foreign terminal poll
    # Campaign two now submits the same request through the shared store and
    # polls it: its own submission must still settle and promote.
    own = other.call("submit", _payload(plan()))
    observed = other.call("status", {"job_id": own["job_id"]})
    assert observed["outcome"] == "improved"
    assert other.incumbent_version == "v2"
    assert other.budget_snapshot()["improver_calls"] == 4 - 1


def test_diagnostics_budget_survives_a_restart(tmp_path):
    class FixtureDiagnostics:
        def diagnose(self, operation, parameters):
            return observation()

    budget = ImprovementBudget(
        improver_calls=2, wall_seconds=3600.0, target_measurements=2, diagnostics=1
    )
    first = _backend_over(
        tmp_path, FixtureJobStore(), budget=budget, diagnostics=FixtureDiagnostics()
    )
    first.call(
        "diagnose",
        {
            "operation": "rerun_measurement",
            "parameters": {},
            "budget": {"improver_calls": 1, "wall_seconds": 60.0, "diagnostics": 1},
        },
    )
    assert first.budget_snapshot()["diagnostics"] == 0
    second = _backend_over(
        tmp_path, FixtureJobStore(), budget=budget, diagnostics=FixtureDiagnostics()
    )
    assert second.budget_snapshot()["diagnostics"] == 0  # recovered, not refunded
    from alphahebe.optimization.control.improvement.tools import ToolError

    with pytest.raises(ToolError, match="diagnostics budget is exhausted"):
        second.call(
            "diagnose",
            {
                "operation": "rerun_measurement",
                "parameters": {},
                "budget": {"improver_calls": 1, "wall_seconds": 60.0, "diagnostics": 1},
            },
        )


def test_snapshot_never_reports_negative_remainders(tmp_path):
    from alphahebe.optimization.control.improvement.contracts import JobUsage

    class OverReportingStore(FixtureJobStore):
        def status(self, job_id):
            job = self._resolve(job_id)
            if job.status == "running":
                job = ImprovementJob(
                    job_id=job.job_id,
                    plan_digest=job.plan_digest,
                    status="succeeded",
                    run_id=job.run_id,
                    request_digest=job.request_digest,
                    effective_version_id="v-huge",
                    effective_configuration=job.effective_configuration,
                    artifacts=("v-huge",),
                    measurement_refs=("e1",),
                    outcome="improved",
                    validated=True,
                    usage=JobUsage(
                        improver_calls=10**9,
                        target_measurements=10**9,
                        training_steps=10**9,
                    ),
                )
                self.jobs[job.job_id] = job
            return job

    engine = _backend_over(tmp_path, OverReportingStore())
    submitted = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": submitted["job_id"]})
    for axis, remaining in engine.budget_snapshot().items():
        if remaining is not None:
            assert remaining >= 0, axis


# --- Loop-2 round-6 regressions: recovery ownership, diagnostics atomicity ---


def test_foreign_poll_then_restart_mints_no_budget(tmp_path):
    from alphahebe.optimization.control.improvement.contracts import JobUsage

    class PartiallyMeasuredStore(FixtureJobStore):
        """Terminal jobs report only training steps (contract-legal)."""

        def status(self, job_id):
            job = self._resolve(job_id)
            if job.status == "running":
                from alphahebe.optimization.control.improvement.contracts import ImprovementJob

                job = ImprovementJob(
                    job_id=job.job_id,
                    plan_digest=job.plan_digest,
                    status="failed",
                    run_id=job.run_id,
                    request_digest=job.request_digest,
                    effective_configuration=job.effective_configuration,
                    failure_kind="execution_error",
                    error="partial run",
                    usage=JobUsage(training_steps=2),
                )
                self.jobs[job.job_id] = job
            return job

    budget = ImprovementBudget(
        improver_calls=2,
        wall_seconds=3600.0,
        target_measurements=2,
        diagnostics=2,
        training_steps=8,
    )
    store = PartiallyMeasuredStore()
    owner = _backend_over(tmp_path, store, budget=budget)
    submitted = owner.call("submit", _payload(plan()))
    owner.call("status", {"job_id": submitted["job_id"]})  # terminal, partial usage

    watcher_dir = tmp_path / "watcher"
    watcher = _backend_over(watcher_dir, store, budget=budget)
    watcher.call("status", {"job_id": submitted["job_id"]})  # foreign terminal poll
    before = watcher.budget_snapshot()

    restarted = _backend_over(watcher_dir, store, budget=budget)
    after = restarted.budget_snapshot()
    assert after == before  # the foreign poll settled nothing on restart
    for axis, remaining in after.items():
        if remaining is not None:
            assert remaining <= getattr(budget, axis), axis


def test_own_submit_after_foreign_poll_and_restart_settles(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="improved", effective_version_id="v2"))
    budget = ImprovementBudget(
        improver_calls=2,
        wall_seconds=3600.0,
        target_measurements=2,
        diagnostics=2,
        training_steps=8,
    )
    owner = _backend_over(tmp_path, store, budget=budget)
    submitted = owner.call("submit", _payload(plan()))

    mine_dir = tmp_path / "mine"
    mine = _backend_over(mine_dir, store, budget=budget)
    mine.call("status", {"job_id": submitted["job_id"]})  # foreign terminal poll
    live = _backend_over(mine_dir, store, budget=budget)
    own = live.call("submit", _payload(plan()))  # same request through shared store
    observed = live.call("status", {"job_id": own["job_id"]})
    assert observed["outcome"] == "improved"
    assert live.incumbent_version == "v2"
    snapshot_live = live.budget_snapshot()

    restarted = _backend_over(mine_dir, store, budget=budget)
    assert restarted.budget_snapshot() == snapshot_live  # no divergence


def test_partial_usage_failed_job_keeps_the_attempt_consumed(tmp_path):
    from alphahebe.optimization.control.improvement.contracts import ImprovementJob, JobUsage

    class PartialStore(FixtureJobStore):
        def status(self, job_id):
            job = self._resolve(job_id)
            if job.status == "running":
                job = ImprovementJob(
                    job_id=job.job_id,
                    plan_digest=job.plan_digest,
                    status="failed",
                    run_id=job.run_id,
                    request_digest=job.request_digest,
                    effective_configuration=job.effective_configuration,
                    failure_kind="execution_error",
                    error="died mid-run",
                    usage=JobUsage(training_steps=2),
                )
                self.jobs[job.job_id] = job
            return job

    engine = _backend_over(
        tmp_path,
        PartialStore(),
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
    snapshot = engine.budget_snapshot()
    assert snapshot["improver_calls"] == 0  # call stays consumed
    assert snapshot["target_measurements"] == 0  # measurement stays consumed
    assert snapshot["training_steps"] == 8 - 2  # measured steps accounted


def test_concurrent_diagnostics_cannot_over_admit(tmp_path):
    import threading

    class CountingDiagnostics:
        calls = 0
        lock = threading.Lock()

        def diagnose(self, operation, parameters):
            with self.lock:
                CountingDiagnostics.calls += 1
            return observation()

    engine = _backend_over(
        tmp_path,
        FixtureJobStore(),
        budget=ImprovementBudget(
            improver_calls=2, wall_seconds=3600.0, target_measurements=2, diagnostics=1
        ),
        diagnostics=CountingDiagnostics(),
    )
    payload = {
        "operation": "rerun_measurement",
        "parameters": {},
        "budget": {"improver_calls": 1, "wall_seconds": 60.0, "diagnostics": 1},
    }
    errors = []

    def run():
        try:
            engine.call("diagnose", dict(payload))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(errors) == 1  # the second was refused at the atomic gate
    assert CountingDiagnostics.calls == 1  # exactly one diagnostic executed
    assert engine.budget_snapshot()["diagnostics"] == 0


def test_crash_mid_diagnostic_keeps_its_charge(tmp_path):
    class ExplodingDiagnostics:
        def diagnose(self, operation, parameters):
            raise RuntimeError("diagnostic infrastructure failed")

    engine = _backend_over(
        tmp_path,
        FixtureJobStore(),
        budget=ImprovementBudget(
            improver_calls=2, wall_seconds=3600.0, target_measurements=2, diagnostics=1
        ),
        diagnostics=ExplodingDiagnostics(),
    )
    payload = {
        "operation": "rerun_measurement",
        "parameters": {},
        "budget": {"improver_calls": 1, "wall_seconds": 60.0, "diagnostics": 1},
    }
    with pytest.raises(RuntimeError):
        engine.call("diagnose", payload)
    # Failed/unknown execution retains its charge, including after restart.
    assert engine.budget_snapshot()["diagnostics"] == 0
    restarted = _backend_over(
        tmp_path,
        FixtureJobStore(),
        budget=ImprovementBudget(
            improver_calls=2, wall_seconds=3600.0, target_measurements=2, diagnostics=1
        ),
    )
    assert restarted.budget_snapshot()["diagnostics"] == 0


def test_foreign_jobs_cannot_be_cancelled(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="no_improvement"))
    owner = _backend_over(tmp_path, store)
    submitted = owner.call("submit", _payload(plan()))
    other = _backend_over(tmp_path / "other", store)
    from alphahebe.optimization.control.improvement.tools import ToolError

    with pytest.raises(ToolError, match="not one of this campaign's jobs"):
        other.call("cancel", {"job_id": submitted["job_id"]})
    assert store.jobs[submitted["job_id"]].status == "running"


# --- Loop-2 round-7 regressions: refunded diagnostics, runtime failures ---


def test_failed_diagnostics_stay_charged_after_restart(tmp_path):

    class ExplodingDiagnostics:
        def diagnose(self, operation, parameters):
            raise RuntimeError("diagnostic infrastructure failed")

    budget = ImprovementBudget(
        improver_calls=2, wall_seconds=3600.0, target_measurements=2, diagnostics=3
    )
    payload = {
        "operation": "rerun_measurement",
        "parameters": {},
        "budget": {"improver_calls": 1, "wall_seconds": 60.0, "diagnostics": 1},
    }
    first = _backend_over(
        tmp_path, FixtureJobStore(), budget=budget, diagnostics=ExplodingDiagnostics()
    )
    for _ in range(3):
        with pytest.raises(RuntimeError):
            first.call("diagnose", payload)
    assert first.budget_snapshot()["diagnostics"] == 0  # failed effects are charged

    restarted = _backend_over(
        tmp_path, FixtureJobStore(), budget=budget, diagnostics=ExplodingDiagnostics()
    )
    assert restarted.budget_snapshot()["diagnostics"] == 0  # restart cannot refund unknown work


def test_runtime_failures_enter_the_error_path(tmp_path):
    from alphahebe.workflows.improvement import ImproverCampaign

    class ExplodingRuntime:
        supports_campaign_deadline = True

        def run_turn(self, instructions, tools, context):
            raise RuntimeError("Pi session failed")

    engine = _backend_over(tmp_path, FixtureJobStore())
    campaign = ImproverCampaign(backend=engine, runtime=ExplodingRuntime(), max_turns=2)
    state = campaign.run()
    assert state.terminal == "stop"
    assert len(state.errors) == 2
    assert any("Pi session failed" in error for error in state.errors)


def test_non_iterable_evidence_refs_do_not_crash_the_campaign(tmp_path):
    from alphahebe.workflows.improvement import ImproverCampaign, TurnResult

    class HostileRuntime:
        supports_campaign_deadline = True

        def run_turn(self, instructions, tools, context):
            return TurnResult(
                final_text='{"action": "stop", "rationale": "done", "evidence_refs": 5}'
            )

    engine = _backend_over(tmp_path, FixtureJobStore())
    campaign = ImproverCampaign(backend=engine, runtime=HostileRuntime(), max_turns=2)
    state = campaign.run()
    assert state.terminal == "stop"
    assert state.errors


# --- Loop-2 round-9 regressions: truncated streams, cross-campaign identity ---


def test_truncated_sse_stream_is_an_error():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _aggregate_sse,
    )

    class TruncatedStream:
        def __iter__(self):
            yield (
                b'data: {"type":"response.output_item.done","item":'
                b'{"type":"message","content":[{"type":"output_text","text":"partial"}]}}\n\n'
            )
            # EOF: no response.completed

    with pytest.raises(RuntimeError, match="without a terminal event"):
        _aggregate_sse(TruncatedStream())

    class CompleteStream:
        def __iter__(self):
            yield (
                b'data: {"type":"response.output_item.done","item":'
                b'{"type":"message","content":[{"type":"output_text","text":"ok"}]}}\n\n'
            )
            yield (
                b'data: {"type":"response.completed","response":{"status":"completed",'
                b'"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}}\n\n'
            )
            yield b"data: [DONE]\n\n"

    aggregated = _aggregate_sse(CompleteStream())
    assert aggregated["status"] == "completed"
    assert aggregated["usage"]["total_tokens"] == 3


def test_cross_campaign_submissions_never_adopt_or_cancel(tmp_path):
    store = FixtureJobStore(ScriptedJob(outcome="no_improvement"))
    owner = _backend_over(tmp_path, store)
    submitted = owner.call("submit", _payload(plan()))

    other_dir = tmp_path / "other"
    other = _backend_over(other_dir, store, run_id="camp-b")
    adopted = other.call("submit", _payload(plan()))
    assert adopted["job_id"] != submitted["job_id"]  # separate identities
    assert len(store.jobs) == 2
    from alphahebe.optimization.control.improvement.tools import ToolError

    with pytest.raises(ToolError, match="not one of this campaign's jobs"):
        other.call("cancel", {"job_id": submitted["job_id"]})
    assert store.jobs[submitted["job_id"]].status == "running"


def test_incomplete_stream_maps_to_length_not_error():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _aggregate_sse,
    )

    class IncompleteStream:
        def __iter__(self):
            yield (
                b'data: {"type":"response.output_item.done","item":'
                b'{"type":"message","content":[{"type":"output_text","text":"partial"}]}}\n\n'
            )
            yield (
                b'data: {"type":"response.incomplete","response":{"status":"incomplete",'
                b'"usage":{"input_tokens":9,"output_tokens":1,"total_tokens":10}}}\n\n'
            )
            yield b"data: [DONE]\n\n"

    aggregated = _aggregate_sse(IncompleteStream())
    assert aggregated["status"] == "incomplete"
    assert aggregated["usage"]["total_tokens"] == 10
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _responses_to_chat,
    )

    chat = _responses_to_chat("gpt-5.6-terra", aggregated)
    assert chat["choices"][0]["finish_reason"] == "length"


# --- Loop-2 round-12 regression: uncertain-then-resolved promotion ---


def test_uncertain_then_resolved_job_promotes_like_a_restart(tmp_path):
    from alphahebe.optimization.control.improvement.contracts import ImprovementJob
    from alphahebe.workflows.improvement import replay_campaign

    class UncertainThenResolvedStore(FixtureJobStore):
        def __init__(self):
            super().__init__(ScriptedJob(outcome="improved", effective_version_id="v-resolved"))
            self._phases: dict[str, int] = {}

        def status(self, job_id):
            job = self._resolve(job_id)
            phase = self._phases.get(job.job_id, 0)
            if job.status == "running" and phase == 0:
                self._phases[job.job_id] = 1
                return ImprovementJob(
                    job_id=job.job_id,
                    plan_digest=job.plan_digest,
                    status="uncertain",
                    run_id=job.run_id,
                    request_digest=job.request_digest,
                    effective_configuration=job.effective_configuration,
                    error="worker lost contact; reconcile before resubmitting",
                )
            return super().status(job_id)

    store = UncertainThenResolvedStore()
    engine = _backend_over(tmp_path, store)
    submitted = engine.call("submit", _payload(plan()))
    engine.call("status", {"job_id": submitted["job_id"]})  # uncertain
    assert engine.incumbent_version is None
    engine.call("status", {"job_id": submitted["job_id"]})  # resolved: improved
    assert engine.incumbent_version == "v-resolved"
    replayed = replay_campaign(tmp_path, "run-1")
    assert replayed["incumbent_version"] == "v-resolved"
    restarted = _backend_over(tmp_path, store)
    assert restarted.incumbent_version == "v-resolved"


# --- Loop-2 rounds 16-18 regressions: wire honesty at both HTTP surfaces ---


def test_chat_content_parts_fold_to_text_not_repr():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _chat_to_responses,
    )

    body = {
        "model": "gpt-5.6-terra-xhigh",
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "be terse"},
                    {"type": "text", "text": " and exact"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "improve the prompt"},
                    {"type": "text", "text": " using dev_score"},
                ],
            },
        ],
    }
    payload = _chat_to_responses(body, "xhigh")
    assert payload["instructions"] == "be terse and exact"
    user_item = next(item for item in payload["input"] if item["role"] == "user")
    assert user_item["content"] == [
        {"type": "input_text", "text": "improve the prompt using dev_score"}
    ]


def test_non_text_content_parts_are_refused():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _BadRequest,
        _chat_to_responses,
    )

    body = {
        "model": "gpt-5.6-terra",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "https://example/x.png"}},
                ],
            },
        ],
    }
    with pytest.raises(_BadRequest, match="content parts must be"):
        _chat_to_responses(body, "xhigh")
    with pytest.raises(_BadRequest, match="must be a string or a list"):
        _chat_to_responses(
            {"model": "gpt-5.6-terra", "messages": [{"role": "user", "content": {"text": "hi"}}]},
            "xhigh",
        )


def test_tool_choice_is_honored_not_forced_to_auto():
    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import (
        _BadRequest,
        _chat_to_responses,
    )

    tools = [
        {
            "type": "function",
            "function": {
                "name": "improve",
                "description": "",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    base = {
        "model": "gpt-5.6-terra",
        "messages": [{"role": "user", "content": "go"}],
        "tools": tools,
    }

    assert _chat_to_responses(base, "xhigh")["tool_choice"] == "auto"
    assert _chat_to_responses({**base, "tool_choice": "none"}, "xhigh")["tool_choice"] == "none"
    assert (
        _chat_to_responses({**base, "tool_choice": "required"}, "xhigh")["tool_choice"]
        == "required"
    )
    forced = _chat_to_responses(
        {**base, "tool_choice": {"type": "function", "function": {"name": "improve"}}}, "xhigh"
    )["tool_choice"]
    assert forced == {"type": "function", "name": "improve"}
    with pytest.raises(_BadRequest, match="tool_choice"):
        _chat_to_responses({**base, "tool_choice": "bogus"}, "xhigh")

    # Without tools and without a choice the payload omits tool_choice entirely.
    bare = _chat_to_responses(
        {"model": "gpt-5.6-terra", "messages": [{"role": "user", "content": "hi"}]}, "xhigh"
    )
    assert "tool_choice" not in bare


def test_tool_server_transport_errors_share_the_structured_shape(tmp_path):
    import json as _json
    import urllib.error
    import urllib.request

    engine = _backend_over(tmp_path, FixtureJobStore())
    server = ToolServer(backend=engine)
    port = server.start()
    base = f"http://127.0.0.1:{port}"
    auth = {"X-Improver-Session": server.session_token}
    try:
        cases = []
        get = urllib.request.Request(f"{base}/tool/status", method="GET")
        cases.append(("GET tool", get, 405, "method_not_allowed"))
        cases.append(
            (
                "unknown route",
                urllib.request.Request(
                    f"{base}/not-a-tool", data=b"{}", headers=auth, method="POST"
                ),
                404,
                "unknown_route",
            )
        )
        cases.append(
            (
                "bad json",
                urllib.request.Request(
                    f"{base}/tool/status", data=b"{not json", headers=auth, method="POST"
                ),
                400,
                "invalid_payload",
            )
        )
        cases.append(
            (
                "wrong token",
                urllib.request.Request(
                    f"{base}/tool/status",
                    data=_json.dumps({"job_id": "job-1"}).encode(),
                    headers={"X-Improver-Session": "wrong-token"},
                    method="POST",
                ),
                403,
                "session_token_mismatch",
            )
        )
        for label, request, code, kind in cases:
            with pytest.raises(urllib.error.HTTPError) as excinfo:
                urllib.request.urlopen(request, timeout=5)
            assert excinfo.value.code == code, label
            body = _json.loads(excinfo.value.read())
            assert body["ok"] is False, label
            assert body["error"]["kind"] == kind, label
            assert isinstance(body["error"]["message"], str) and body["error"]["message"], label
    finally:
        server.stop()


def test_loopback_refuses_bad_requests_with_400_and_structured_404():
    import json as _json
    import urllib.error
    import urllib.request

    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import CodexLoopback

    loopback = CodexLoopback(api_token="tok", auth_path="/nonexistent/auth.json")
    port = loopback.start()
    auth = {"Authorization": "Bearer tok"}
    try:
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/nope", headers=auth, method="POST"
                ),
                timeout=5,
            )
        assert excinfo.value.code == 404
        assert _json.loads(excinfo.value.read())["error"]["type"] == "invalid_request_error"

        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=_json.dumps(
                {
                    "model": "gpt-5.6-terra",
                    "messages": [
                        {"role": "user", "content": [{"type": "image_url", "image_url": {}}]}
                    ],
                }
            ).encode(),
            headers=auth,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=5)
        assert excinfo.value.code == 400
        assert _json.loads(excinfo.value.read())["error"]["type"] == "invalid_request_error"
    finally:
        loopback.stop()


# --- Loop-2 rounds 19-20 regressions: unhashable actions, wire containment ---


def test_unhashable_decision_action_is_an_error_not_a_crash(tmp_path):
    from alphahebe.workflows.improvement import ImproverCampaign, TurnResult

    class HostileRuntime:
        supports_campaign_deadline = True

        def __init__(self):
            self.turns = 0

        def run_turn(self, instructions, tools, context):
            self.turns += 1
            if self.turns == 1:
                return TurnResult(
                    final_text='{"action": ["retain"], "rationale": "degenerate output"}'
                )
            return TurnResult(final_text='{"action": "stop", "rationale": "done"}')

    engine = _backend_over(tmp_path, FixtureJobStore())
    campaign = ImproverCampaign(backend=engine, runtime=HostileRuntime(), max_turns=2)
    state = campaign.run()
    assert state.terminal == "stop"
    assert any("degenerate output" in error for error in state.errors)


def test_unhashable_submit_action_gets_invalid_submission(tmp_path):
    from alphahebe.optimization.control.improvement.tools import ToolError

    engine = _backend_over(tmp_path, FixtureJobStore())
    with pytest.raises(ToolError) as excinfo:
        engine.call("submit", {"action": ["improve"], "method": "sft", "rationale": "x"})
    assert excinfo.value.kind == "invalid_submission"


def test_loopback_answers_every_malformed_shape_on_the_wire():
    import json as _json
    import urllib.error
    import urllib.request

    from tests.fixtures.legacy_examples.workflows._improver_demo.codex_loopback import CodexLoopback

    loopback = CodexLoopback(api_token="tok", auth_path="/nonexistent/auth.json")
    port = loopback.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/chat/completions"
        headers = {"Authorization": "Bearer tok", "Content-Type": "application/json"}

        # Non-object message entries previously died mid-handler and closed
        # the socket without any status line at all.
        request = urllib.request.Request(
            url,
            data=_json.dumps({"model": "gpt-5.6-terra", "messages": ["hello"]}).encode(),
            headers=headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=5)
        assert excinfo.value.code == 502
        assert _json.loads(excinfo.value.read())["error"]["type"] == "loopback_error"

        # A non-object function choice is refused as a 400, not an escape.
        request = urllib.request.Request(
            url,
            data=_json.dumps(
                {
                    "model": "gpt-5.6-terra",
                    "messages": [{"role": "user", "content": "hi"}],
                    "tool_choice": {"type": "function", "function": "improve"},
                }
            ).encode(),
            headers=headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(request, timeout=5)
        assert excinfo.value.code == 400
        assert _json.loads(excinfo.value.read())["error"]["type"] == "invalid_request_error"
    finally:
        loopback.stop()


def test_capabilities_wire_encodes_frozensets_as_sorted_lists(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    result = engine.call("capabilities", {})
    artifacts = result["capabilities"][0]["supported_artifacts"]
    assert artifacts == ["model"]
    assert not isinstance(artifacts, str)

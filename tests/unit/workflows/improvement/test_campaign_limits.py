"""Durable campaign caps guard real dispatch boundaries, including failed turns."""

from dataclasses import asdict, replace

import pytest

from alphahebe.optimization.control.improvement.contracts import ImprovementBudget
from alphahebe.optimization.control.improvement.tools import ToolError
from alphahebe.optimization.search.decision import TurnResult
from alphahebe.workflows.improvement import ImproverCampaign
from tests.fixtures.legacy_examples.workflows.fixtures import FixtureJobStore
from tests.unit.workflows.improvement.test_review_fixes import _backend_over, _payload, plan


class Runtime:
    supports_campaign_deadline = True

    def __init__(self, result=None):
        self.calls = 0
        self.contexts = []
        self.result = result

    def run_turn(self, instructions, tools, context):
        self.calls += 1
        self.contexts.append(context)
        if isinstance(self.result, BaseException):
            raise self.result
        return TurnResult(self.result or '{"action":"retain","rationale":"measured incumbent"}')


def test_campaign_budget_cannot_be_increased_after_restart(tmp_path):
    cap = ImprovementBudget(1, 60, target_measurements=1, training_steps=2)
    _backend_over(tmp_path, FixtureJobStore(), budget=cap)
    for change in ({"improver_calls": 2}, {"wall_seconds": 120}, {"training_steps": None}):
        with pytest.raises(ValueError, match="budget changed"):
            _backend_over(tmp_path, FixtureJobStore(), budget=replace(cap, **change))


def test_completed_campaign_reopens_without_runtime_even_after_expiry(tmp_path, monkeypatch):
    import alphahebe.optimization.control.improvement.tools as owner

    now = [1000.0]
    monkeypatch.setattr(owner.time, "time", lambda: now[0])
    runtime = Runtime()
    first = _backend_over(tmp_path, FixtureJobStore())
    state = ImproverCampaign(first, runtime, max_turns=2).run()
    assert state.turns == 1 and state.terminal == "retain"
    now[0] += 10000
    reopened = _backend_over(tmp_path, FixtureJobStore())
    restored = ImproverCampaign(reopened, object(), max_turns=2).run()
    assert restored.turns == 1 and restored.terminal == "retain"
    assert runtime.calls == 1


def test_failed_turns_are_not_free_on_reopen(tmp_path):
    runtime = Runtime(RuntimeError("model failed after request"))
    first = _backend_over(tmp_path, FixtureJobStore())
    result = ImproverCampaign(first, runtime, max_turns=2).run()
    assert result.turns == 2 and len(result.errors) == 2
    assert len([entry for entry in first.entries() if entry.kind == "turn_started"]) == 2
    second = _backend_over(tmp_path, FixtureJobStore())
    restored = ImproverCampaign(second, runtime, max_turns=2).run()
    assert restored.terminal == "stop" and restored.turns == 2
    assert runtime.calls == 2
    with pytest.raises(ValueError, match="max_turns changed"):
        ImproverCampaign(second, runtime, max_turns=3).run()


def test_crash_with_unknown_turn_never_redispatches(tmp_path):
    runtime = Runtime(KeyboardInterrupt("killed after request"))
    first = _backend_over(tmp_path, FixtureJobStore())
    with pytest.raises(KeyboardInterrupt):
        ImproverCampaign(first, runtime, max_turns=2).run()
    second = _backend_over(tmp_path, FixtureJobStore())
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        ImproverCampaign(second, runtime, max_turns=2).run()
    assert runtime.calls == 1


def test_expired_campaign_keeps_reconciliation_and_cancel_available(tmp_path, monkeypatch):
    import alphahebe.optimization.control.improvement.tools as owner

    now = [1000.0]
    monkeypatch.setattr(owner.time, "time", lambda: now[0])
    store = FixtureJobStore()
    engine = _backend_over(tmp_path, store)
    engine.bind_campaign(2)
    submitted = engine.call("submit", _payload(plan()))
    now[0] += 10000
    reopened = _backend_over(tmp_path, store)
    with pytest.raises(ToolError, match="wall budget"):
        reopened.call("submit", _payload(plan(total_steps=1)))
    assert reopened.call("submit", _payload(plan()))["job_id"] == submitted["job_id"]
    assert reopened.call("status", {"job_id": submitted["job_id"]})["job_id"] == submitted["job_id"]
    assert reopened.call("cancel", {"job_id": submitted["job_id"]})["job_id"] == submitted["job_id"]
    assert len(store.jobs) == 1


def test_child_wall_cap_must_fit_before_submission(tmp_path):
    cap = ImprovementBudget(2, 1, target_measurements=2, training_steps=4)
    store = FixtureJobStore()
    engine = _backend_over(tmp_path, store, budget=cap)
    engine.bind_campaign(1)
    with pytest.raises(ToolError, match="wall budget"):
        engine.call("submit", _payload(plan()))
    assert not store.jobs


def test_unsupported_runtime_refused_before_turn_or_measurement(tmp_path):
    engine = _backend_over(tmp_path, FixtureJobStore())
    with pytest.raises(ValueError, match="invocation deadline"):
        ImproverCampaign(engine, object()).run()
    assert not [
        entry for entry in engine.entries() if entry.kind in {"turn_started", "observation_served"}
    ]


def test_capped_training_cannot_accept_uncapped_alternate_step_key(tmp_path):
    from alphahebe.optimization.control.improvement.tools import CampaignLedger

    ledger = CampaignLedger(ImprovementBudget(1, 60, target_measurements=1, training_steps=2))
    request = plan(
        configuration={"num_updates": 10}, budget=ImprovementBudget(1, 60, target_measurements=1)
    )
    with pytest.raises(ToolError, match="uncapped training"):
        ledger.check_and_reserve(request)


def test_campaign_parser_reuses_model_options_and_keeps_budgets_separate(tmp_path):
    from alphahebe.workflows.numeric.campaign import parse_campaign_config

    model = {
        "provider": "local",
        "model": "fixture",
        "base_url": "http://127.0.0.1:8000/v1",
        "sdk_path": "sdk",
        "timeout_seconds": 5,
        "api_key_env": "TEST_MODEL_KEY",
    }
    raw = {
        "repository": "history",
        "run_id": "run",
        "parent_version_id": "version",
        "optimizer": {**model, "isolate_process_group": False},
        "decision": model,
        "budget": asdict(
            ImprovementBudget(2, 60, target_measurements=20, optimizer_calls=2, training_steps=0)
        ),
    }
    actual = parse_campaign_config(raw, base_dir=tmp_path)
    assert actual["repository"] == str(tmp_path / "history")
    assert actual["optimizer"]["sdk_path"] == str(tmp_path / "sdk")
    assert actual["budget"] == raw["budget"]
    assert actual["max_turns"] == 1
    assert not (tmp_path / "history").exists()
    with pytest.raises(ValueError, match="one decision session"):
        parse_campaign_config({**raw, "max_turns": 2}, base_dir=tmp_path)


def test_turn_intent_persistence_failure_never_calls_runtime(tmp_path, monkeypatch):
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.bind_campaign(1)
    original = engine.journal

    def fail(kind, payload):
        if kind == "turn_started":
            raise OSError("cannot persist dispatch")
        return original(kind, payload)

    monkeypatch.setattr(engine, "journal", fail)
    runtime = Runtime()
    with pytest.raises(OSError, match="persist dispatch"):
        ImproverCampaign(engine, runtime, max_turns=1).run()
    assert runtime.calls == 0


def test_clock_rollback_cannot_extend_campaign_on_reopen(tmp_path, monkeypatch):
    import alphahebe.optimization.control.improvement.tools as owner

    now = [1000.0]
    monkeypatch.setattr(owner.time, "time", lambda: now[0])
    engine = _backend_over(tmp_path, FixtureJobStore())
    engine.bind_campaign(2)
    now[0] += 10
    turn, _ = engine.reserve_turn()
    engine.journal("turn_completed", {"turn": turn, "status": "failed"})
    now[0] -= 5
    with pytest.raises(ValueError, match="clock moved backwards"):
        _backend_over(tmp_path, FixtureJobStore())


def test_wall_remainder_is_advertised_and_unsupported_job_store_is_refused(tmp_path):
    store = FixtureJobStore()
    store.supports_job_deadline = False
    engine = _backend_over(tmp_path, store)
    engine.bind_campaign(1)
    assert 0 < engine.budget_snapshot()["wall_seconds"] <= 3600
    with pytest.raises(ToolError, match="declared job deadlines"):
        engine.call("submit", _payload(plan()))
    assert not store.jobs


def test_lost_decision_persistence_does_not_complete_turn(tmp_path, monkeypatch):
    engine = _backend_over(tmp_path, FixtureJobStore())
    original = engine.journal

    def fail(kind, payload):
        if kind == "decision":
            raise OSError("decision write failed")
        return original(kind, payload)

    monkeypatch.setattr(engine, "journal", fail)
    runtime = Runtime()
    with pytest.raises(OSError, match="decision write failed"):
        ImproverCampaign(engine, runtime, max_turns=2).run()
    reopened = _backend_over(tmp_path, FixtureJobStore())
    with pytest.raises(RuntimeError, match="outcome is unknown"):
        ImproverCampaign(reopened, runtime, max_turns=2).run()
    assert runtime.calls == 1

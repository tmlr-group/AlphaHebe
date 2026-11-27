"""Outer limits survive failed calls/restarts and are independent of replay."""

import pytest

from alphahebe.runs.budget import RunBudget, RunBudgetExceeded, RunBudgetLedger
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.optimization.lifecycle.metering import BudgetedReflection


def test_reserved_unknown_attempt_survives_restart_without_refund(tmp_path):
    limits = RunBudget(reflection_calls=1)
    path = tmp_path / "budget.json"
    ledger = RunBudgetLedger(path, limits, {"run": "a"})
    journal = SearchJournal(tmp_path / "calls.json", {"run": "a"})

    def unknown():
        ledger.reserve("reflection_calls")
        raise RuntimeError("disconnected after dispatch")

    with pytest.raises(RuntimeError, match="disconnected"):
        journal.call({"prompt": "one"}, unknown)
    restored = RunBudgetLedger(path, limits, {"run": "a"}, resume=True)
    assert restored.snapshot()["reserved"]["reflection_calls"] == 1
    with pytest.raises(RunBudgetExceeded):
        restored.reserve("reflection_calls")
    replay = SearchJournal(tmp_path / "calls.json", {"run": "a"}, resume=True)
    with pytest.raises(RuntimeError, match="unresolved"):
        replay.call({"prompt": "one"}, lambda: pytest.fail("must not retry unknown effect"))
    with pytest.raises(ValueError, match="identity"):
        RunBudgetLedger(path, RunBudget(reflection_calls=2), {"run": "a"}, resume=True)


def test_expired_deadline_survives_restart_but_completed_replay_remains_available(
    tmp_path, monkeypatch
):
    import alphahebe.runs.budget as module

    clock = [100.0]
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    limits = RunBudget(reflection_calls=1, wall_seconds=5)
    ledger = RunBudgetLedger(tmp_path / "budget.json", limits, {})
    journal = SearchJournal(tmp_path / "calls.json", {})

    def call():
        assert ledger.reserve("reflection_calls", timeout_s=30) == 5
        return "completed"

    assert journal.call({"id": 1}, call) == "completed"
    clock[0] = 110
    restored = RunBudgetLedger(tmp_path / "budget.json", limits, {}, resume=True)
    with pytest.raises(RunBudgetExceeded, match="wall"):
        restored.reserve("reflection_calls")
    replay = SearchJournal(tmp_path / "calls.json", {}, resume=True)
    assert replay.call({"id": 1}, lambda: pytest.fail("completed replay is free")) == "completed"
    assert restored.snapshot()["reserved"]["reflection_calls"] == 1


def test_search_cannot_spend_promotion_capacity(tmp_path):
    ledger = RunBudgetLedger(
        tmp_path / "budget.json", RunBudget(search_measurements=2, promotion_measurements=4), {}
    )
    ledger.reserve("search_measurements", 2)
    with pytest.raises(RunBudgetExceeded, match="search"):
        ledger.reserve("search_measurements")
    ledger.reserve("promotion_measurements", 4)
    assert ledger.snapshot()["reserved"]["promotion_measurements"] == 4


def test_reflection_batch_reserves_all_attempts_and_propagates_outer_timeout(tmp_path):
    class Transport:
        run_identity = {"model": "fixture"}

        def propose(self, messages):
            pytest.fail("wall deadline must use timeout-capable transport")

        def propose_with_timeout(self, messages, *, timeout_s):
            assert 0 < timeout_s <= 5
            return "answer"

        def propose_batch_observed_with_timeout(self, messages, *, timeout_s):
            assert 0 < timeout_s <= 5
            raise RuntimeError("batch outcome unknown")

    ledger = RunBudgetLedger(
        tmp_path / "budget.json", RunBudget(reflection_calls=3, wall_seconds=5), {}
    )
    model = BudgetedReflection(Transport(), ledger)
    assert model.propose([]) == "answer"
    with pytest.raises(RuntimeError, match="unknown"):
        model.propose_batch_observed_with_timeout([[], []], timeout_s=100)
    with pytest.raises(RunBudgetExceeded):
        model.propose([])
    assert ledger.snapshot()["reserved"]["reflection_calls"] == 3


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_outer_counter_refuses_invalid_units(value):
    with pytest.raises(ValueError):
        RunBudget.from_config({"search_measurements": value})


def test_native_promotion_and_retry_capacity_checked_before_execution(tmp_path):
    from alphahebe.integrations.diana.optimization.optimize import run
    from tests.integration.diana.optimization.test_optimization import Reflection, configuration

    config = configuration("http://unused")
    config["search"]["configuration"]["task_retries"] = 2
    config["run_budget"] = {"search_measurements": 2, "promotion_measurements": 2}
    with pytest.raises(ValueError, match="search_measurements"):
        run(config, tmp_path / "output", reflection=Reflection())
    assert not (tmp_path / "output").exists()
    config["run_budget"] = {"search_measurements": 3, "promotion_measurements": 1}
    with pytest.raises(ValueError, match="promotion_measurements"):
        run(config, tmp_path / "output", reflection=Reflection())
    assert not (tmp_path / "output").exists()

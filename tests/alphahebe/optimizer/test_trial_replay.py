"""Completed method receipts cannot authorize another external measurement."""

import pytest

from alphahebe.runs.search_journal import SearchJournal
from tests.alphahebe.optimizer.test_recovery import RestorableTrials, propose
from tests.alphahebe.optimizer.test_workflow import optimize


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_completed_method_with_old_trial_prefix_never_dispatches(tmp_path, method):
    path = tmp_path / "method.json"
    trials_path = path.with_suffix(".trials.json")
    first_runner = RestorableTrials()
    prefixes = []

    def finish(tools):
        name = propose(tools)
        prefixes.append(trials_path.read_bytes())
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": name, "reason": "Measured improvement"})

    result, _, _ = optimize(
        finish, method=method, trials=first_runner, journal=SearchJournal(path, {})
    )
    assert result.search_record["selected"] == "candidate-0001"
    assert first_runner.executions == ["baseline", "candidate-0001"]
    completed_outer = path.read_bytes()
    trials_path.write_bytes(prefixes[0])

    for _ in range(2):
        resumed = RestorableTrials()
        with pytest.raises(RuntimeError, match="missing a committed measurement receipt"):
            optimize(
                lambda _: pytest.fail("Completed method replay must not call a model"),
                method=method,
                trials=resumed,
                journal=SearchJournal(path, {}, resume=True),
            )
        assert not resumed.executions
        assert resumed.trials_used == 1
        assert trials_path.read_bytes() == prefixes[0]
        assert path.read_bytes() == completed_outer


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_completed_method_replays_receipts_and_budget_without_execution(tmp_path, method):
    path = tmp_path / "method.json"

    def finish(tools):
        name = propose(tools)
        tools["evaluate_candidate"]({"candidate_id": name})
        tools["finish"]({"candidate_id": name, "reason": "Measured improvement"})

    expected, _, _ = optimize(
        finish, method=method, trials=RestorableTrials(), journal=SearchJournal(path, {})
    )
    saved_trials = path.with_suffix(".trials.json").read_bytes()
    for _ in range(2):
        resumed = RestorableTrials()
        actual, session, _ = optimize(
            lambda _: pytest.fail("Completed method replay must not call a model"),
            method=method,
            trials=resumed,
            journal=SearchJournal(path, {}, resume=True),
        )
        assert actual == expected
        assert session.calls == 0
        assert not resumed.executions
        assert resumed.trials_used == 2
        assert path.with_suffix(".trials.json").read_bytes() == saved_trials


@pytest.mark.parametrize("method", ["gepa", "meta-harness"])
def test_old_tool_checkpoint_cannot_ignore_newer_measurement_receipts(tmp_path, method):
    path = tmp_path / "method.json"
    checkpoint_path = path.with_suffix(".checkpoint.json")
    first_runner = RestorableTrials()
    checkpoints = []

    def interrupted(tools):
        name = propose(tools)
        checkpoints.append(checkpoint_path.read_bytes())
        tools["evaluate_candidate"]({"candidate_id": name})
        raise TimeoutError("Crash after a committed evaluation")

    with pytest.raises(TimeoutError, match="after a committed evaluation"):
        optimize(interrupted, method=method, trials=first_runner, journal=SearchJournal(path, {}))
    assert first_runner.executions == ["baseline", "candidate-0001"]
    saved_trials = path.with_suffix(".trials.json").read_bytes()
    checkpoint_path.write_bytes(checkpoints[0])

    for _ in range(2):
        resumed = RestorableTrials()
        with pytest.raises(ValueError, match="calls outside its tool checkpoint"):
            optimize(
                lambda _: pytest.fail("Unmatched trial history must stop before a model call"),
                method=method,
                trials=resumed,
                journal=SearchJournal(path, {}, resume=True),
            )
        assert not resumed.executions
        assert resumed.trials_used == 1
        assert checkpoint_path.read_bytes() == checkpoints[0]
        assert path.with_suffix(".trials.json").read_bytes() == saved_trials

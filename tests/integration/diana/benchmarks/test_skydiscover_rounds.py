import json

import pytest

from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from examples.text_opt_methods.harness_optimization.skydiscover.rounds import _rounds


def test_continuation_keeps_best_valid_source_and_restarts_for_new_harness(tmp_path):
    calls = []
    results = [
        ("a", None),
        ("b", 5),
        ("c", 4),
        ("d", None),
        ("e", 6),
        ("f", 7),
        ("other-a", 1),
        ("other-b", 2),
        ("other-c", 1),
    ]
    scores = dict(results)
    submissions = iter(scores)

    def solve(source, feedback, execution_id):
        calls.append((source, feedback, execution_id))
        return {"source": next(submissions)}

    def judge(source):
        return {"reward": scores[source], "feedback": {"judged": source}}

    base = tmp_path / "base"
    rows, best = _rounds(base, {"harness": "baseline"}, "seed", 6, solve, judge)
    assert [source for source, _, _ in calls] == ["seed", "seed", "b", "b", "b", "e"]
    assert [feedback for _, feedback, _ in calls] == [
        None,
        {"judged": "a"},
        {"judged": "b"},
        {"judged": "b"},
        {"judged": "b"},
        {"judged": "e"},
    ]
    assert len({execution for _, _, execution in calls}) == 6
    assert best["source"] == "f"
    assert _rounds(base, {"harness": "baseline"}, "seed", 6, solve, judge) == (rows, best)
    assert len(calls) == 6
    other = tmp_path / "other"
    _rounds(other, {"harness": "other"}, "seed", 3, solve, judge)
    assert [source for source, _, _ in calls[6:]] == ["seed", "other-a", "other-b"]
    with pytest.raises(ValueError, match="different binding"):
        _rounds(base, {"harness": "other"}, "seed", 6, solve, judge)


def test_checkpoint_resumes_verifier_with_saved_source(tmp_path):
    generated, evaluated = [], []

    def solve(source, feedback, execution_id):
        generated.append(source)
        return {"source": f"candidate-{len(generated)}"}

    def judge(source):
        evaluated.append(source)
        if len(evaluated) == 1:
            raise RuntimeError("verifier outage")
        return {"reward": 1, "feedback": {"judged": source}}

    with pytest.raises(RuntimeError, match="outage"):
        _rounds(tmp_path, {}, "seed", 2, solve, judge)
    _rounds(tmp_path, {}, "seed", 2, solve, judge)
    assert generated == ["seed", "candidate-1"]
    assert evaluated == ["candidate-1", "candidate-1", "candidate-2"]


def test_interrupted_dispatch_charges_slot_without_replaying_model(tmp_path):
    def interrupted(*args):
        raise RuntimeError("host interruption")

    with pytest.raises(RuntimeError, match="interruption"):
        _rounds(tmp_path, {}, "seed", 2, interrupted, None)

    def solve(source, feedback, execution_id):
        saved = json.loads((tmp_path / "solve-01" / "dispatch.json").read_text())
        assert execution_id != saved["execution_id"]
        assert source == "seed"
        assert feedback == {"outcome": "interrupted_dispatch"}
        return {"source": None}

    rows, best = _rounds(tmp_path, {}, "seed", 2, solve, None)
    assert best is None
    assert [row["feedback"]["outcome"] for row in rows] == [
        "interrupted_dispatch",
        "no_submission",
    ]


def test_retry_solver_advances_only_after_a_valid_program_and_replays(tmp_path):
    attempts = []
    submissions = iter([None, "invalid", "first", "second"])

    def solve(source, feedback, execution_id):
        attempts.append((source, feedback, execution_id))
        return {"source": next(submissions)}

    def judge(source):
        reward = {"invalid": None, "first": 5, "second": 4}[source]
        return {"reward": reward, "feedback": {"judged": source}}

    args = (tmp_path, {}, "seed", 2, solve, judge)
    rows, best = _rounds(*args, retry_solver_output=True)
    assert [row["attempts_used"] for row in rows] == [3, 1]
    assert best["source"] == "first"
    assert [source for source, _, _ in attempts] == ["seed", "seed", "seed", "first"]
    assert [feedback for _, feedback, _ in attempts] == [
        None,
        {"outcome": "no_submission", "next_attempt": 2},
        {"judged": "invalid", "next_attempt": 3},
        {"judged": "first"},
    ]
    assert len({execution_id for _, _, execution_id in attempts}) == 4
    assert _rounds(*args, retry_solver_output=True) == (rows, best)
    assert len(attempts) == 4
    with pytest.raises(ValueError, match="different binding"):
        _rounds(*args, retry_solver_output=False)


def test_retry_solver_recovers_dispatch_and_rejudges_saved_program(tmp_path):
    generated, reclaimed = [], []

    def interrupted(*args):
        raise RuntimeError("host interruption")

    def unavailable(_):
        raise RuntimeError("verifier outage")

    def solve(_, feedback, execution_id):
        assert feedback == {"outcome": "interrupted_dispatch", "next_attempt": 2}
        generated.append(execution_id)
        return {"source": "program"}

    def judge(source):
        assert source == "program"
        return {"reward": 1, "feedback": {"judged": source}}

    kwargs = {"retry_solver_output": True, "reclaim_interrupted": reclaimed.append}
    with pytest.raises(RuntimeError, match="host interruption"):
        _rounds(tmp_path, {}, "seed", 1, interrupted, judge, **kwargs)
    with pytest.raises(RuntimeError, match="verifier outage"):
        _rounds(tmp_path, {}, "seed", 1, solve, unavailable, **kwargs)
    rows, best = _rounds(tmp_path, {}, "seed", 1, solve, judge, **kwargs)
    assert len(generated) == 1
    assert rows[0]["attempts_used"] == 2
    assert best["source"] == "program"
    first = tmp_path / "solve-01" / "attempt-0001"
    assert (
        json.loads((first / "verdict.json").read_text())["feedback"]["outcome"]
        == "interrupted_dispatch"
    )
    assert reclaimed == [json.loads((first / "dispatch.json").read_text())["execution_id"]]
    assert reclaimed[0] not in generated


def test_solver_normal_empty_stop_uses_diana_receipt_only_when_retries_enabled():
    from dataclasses import dataclass

    pytest.importorskip("alphadiana")
    from alphadiana.harness.base import AgentResponse

    from examples.text_opt_methods.harness_optimization.skydiscover.rounds import _solve

    @dataclass
    class Task:
        problem: str
        metadata: dict

    failure = RuntimeError("Native harness failed during protocol [ValueError]")
    failure.error_type = "native_harness_protocol"
    failure.cause_type = "ValueError"
    failure.partial_response = AgentResponse(
        answer=None,
        response_json={
            "native_partial_response": {
                "answer": "",
                "finish_reason": "stop",
                "response_json": {"tool_budget": {"max_tool_calls": 16}},
            }
        },
    )

    class Agent:
        def solve(self, _):
            raise failure

    args = (Agent(), Task("problem", {}), "problem", "seed", None, "execution")
    with pytest.raises(RuntimeError, match="Native harness failed during protocol"):
        _solve(*args, retry_solver_output=False)
    assert _solve(*args, retry_solver_output=True)["source"] is None
    failure.error_type = "native_harness_execution"
    with pytest.raises(RuntimeError, match="Native harness failed during protocol"):
        _solve(*args, retry_solver_output=True)


@pytest.mark.parametrize("last_attempt_valid", [True, False])
def test_default_solver_retry_limit_allows_eleven_attempts(tmp_path, last_attempt_valid):
    attempts = []

    def solve(source, feedback, execution_id):
        attempts.append(execution_id)
        return {"source": "valid" if last_attempt_valid and len(attempts) == 11 else None}

    def judge(source):
        assert source == "valid"
        return {"reward": 1, "feedback": {"outcome": "valid"}}

    args = (tmp_path, {}, "seed", 1, solve, judge)
    for _ in range(2):
        if last_attempt_valid:
            rows, _ = _rounds(*args, retry_solver_output=True)
            assert rows[0]["attempts_used"] == 11
        else:
            with pytest.raises(OutputRetryExhausted, match="Solver.*round 1.*11 attempts"):
                _rounds(*args, retry_solver_output=True)
    assert len(set(attempts)) == len(attempts) == 11
    assert len(list((tmp_path / "solve-01").glob("attempt-*/verdict.json"))) == 11

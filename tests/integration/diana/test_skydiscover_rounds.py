import json

import pytest

from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import _rounds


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

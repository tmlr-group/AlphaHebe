"""Constructed final-evaluation callbacks: reuse must save real executions."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
)
from alphahebe.runs.frozen_evaluation import FrozenEvaluationCache


def cache(path, runtime=None, evaluator=None):
    return FrozenEvaluationCache(
        path,
        runtime_identity=runtime or {"model": "constructed", "effort": "medium"},
        evaluator_identity=evaluator or {"code": "constructed-scorer-v1"},
    )


def runner(calls, *, repeats=3, workers=2, label="left", guidance="reason", text="input"):
    rows = [
        LabeledExample("a", {"text": text}, label, {"reason": guidance}),
        LabeledExample("b", {"text": "other"}, "right" if label == "left" else "left"),
    ]

    def execute(candidate, public, **kwargs):
        calls.append(kwargs["execution_id"])
        return {"prediction": "left" if public["text"] == text else "right", "evidence": {}}

    return RepeatedClassificationTrials(
        rows,
        classes=("left", "right"),
        execute=execute,
        candidate_digest=digest,
        repeats=repeats,
        workers=workers,
    )


def measure(r, c, name="first", candidate=None, **kwargs):
    return r.measure_frozen(
        candidate or {"prompt": "seed"},
        ("a", "b"),
        cache=c,
        execution_id=name,
        timeout_s=30,
        **kwargs,
    )


def test_same_frozen_artifact_reuses_after_restart_but_training_stays_fresh(tmp_path):
    calls = []
    first = measure(runner(calls), cache(tmp_path))
    second = measure(runner(calls), cache(tmp_path), "different-arm")
    assert not first["reused"] and second["reused"]
    assert second["execution_id"] == "first"
    assert first["result"] == second["result"]
    assert len(calls) == 6
    r = runner(calls)
    r.measure({"prompt": "seed"}, ("a", "b"), execution_id="fresh-training", timeout_s=30)
    assert len(calls) == 12
    assert not r.reports  # final measurements never enter optimizer feedback


@pytest.mark.parametrize(
    "change",
    [
        "artifact",
        "model",
        "effort",
        "scorer",
        "repeat",
        "workers",
        "label",
        "guidance",
        "input",
        "order",
        "timeout",
    ],
)
def test_result_affecting_changes_do_not_reuse(tmp_path, change):
    calls = []
    measure(runner(calls), cache(tmp_path))
    options = {}
    if change in ("repeat", "workers", "label", "guidance", "input"):
        options[{"repeat": "repeats", "input": "text"}.get(change, change)] = {
            "repeat": 2,
            "workers": 1,
            "label": "right",
            "guidance": "different",
            "input": "changed",
        }[change]
    r = runner(calls, **options)
    c = cache(
        tmp_path,
        runtime={
            "model": "other" if change == "model" else "constructed",
            "effort": "high" if change == "effort" else "medium",
        },
        evaluator={"code": "other" if change == "scorer" else "constructed-scorer-v1"},
    )
    result = r.measure_frozen(
        {"prompt": "new" if change == "artifact" else "seed"},
        ("b", "a") if change == "order" else ("a", "b"),
        cache=c,
        execution_id="second",
        timeout_s=31 if change == "timeout" else 30,
    )
    assert not result["reused"]
    assert len(calls) > 6


def test_independent_retests_are_explicit_and_never_reused(tmp_path):
    calls = []
    for i in range(3):
        result = measure(runner(calls), cache(tmp_path), str(i), independent=True)
        assert not result["reused"]
    assert len(calls) == 18


def test_two_controllers_measure_same_key_only_once(tmp_path):
    calls = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(measure, runner(calls), cache(tmp_path), str(i)) for i in range(2)]
        results = [f.result() for f in futures]
    assert sorted(r["reused"] for r in results) == [False, True]
    assert len(calls) == 6


@pytest.mark.parametrize("outcome", ["exception", "incomplete", "error"])
def test_failed_or_incomplete_evaluation_is_not_successfully_cached(tmp_path, outcome):
    c = cache(tmp_path)

    def execute():
        if outcome == "exception":
            raise RuntimeError("constructed transport failure")
        if outcome == "error":
            return {"status": "complete", "error": "failed"}
        return {"status": "pending"}

    args = dict(
        artifact_digest="artifact",
        dataset_identity={"version": 1},
        sampling_identity={"repeats": 3},
        execution_id="failed",
        execute=execute,
    )
    with pytest.raises((ValueError, RuntimeError)):
        c.evaluate(**args)
    row = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert row["status"] == "failed" and "result" not in row
    with pytest.raises(RuntimeError, match="reconcile"):
        c.evaluate(**{**args, "execute": lambda: {"status": "complete"}})


def test_cache_corruption_is_not_returned(tmp_path):
    calls = []
    measure(runner(calls), cache(tmp_path))
    path = next(tmp_path.glob("*.json"))
    row = json.loads(path.read_text())
    row["result"]["measurement"]["metrics"]["accuracy"] = 0.2
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="digest"):
        measure(runner(calls), cache(tmp_path))
    assert len(calls) == 6

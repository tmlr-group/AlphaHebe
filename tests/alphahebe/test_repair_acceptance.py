"""Constructed generic output fixtures, not claims about live model quality."""

import pytest

from alphahebe.evidence.repair import assess_checks, bind_checks, compare_training_outputs


@pytest.mark.parametrize(
    "audit",
    [
        {"correct_to_incorrect": 1, "counts": {"unverified": 0}},
        {"correct_to_incorrect": 0, "counts": {"unverified": 1}},
    ],
)
def test_shared_hebe_gate_handles_extra_audit_without_repair_promises(audit):
    from types import SimpleNamespace

    from alphahebe.optimizer.workflow import _ToolState

    state = object.__new__(_ToolState)
    state.owner = SimpleNamespace(max_repair_attempts=1)
    state.rows = {"first": {}, "revision": {"repair_attempt": 1}}
    assert state._acceptance_gate("first", None, audit)["status"] == "repair_required"
    released = state._acceptance_gate("revision", None, audit)
    assert released["status"] == "released"
    assert released["unresolved"]


@pytest.mark.parametrize("mode", ["complete", "failed", "missing_input", "changed_input"])
def test_extra_audit_does_not_call_incomplete_or_changed_inputs_confirmed_losses(mode):
    before = evidence(["correct"])
    after = evidence(["wrong"])
    for data, score in ((before, 1.0), (after, 0.0)):
        data.update(batch={"split": "train", "example_ids": ["task"]}, scores=[score])
        data["examples"][0]["agreement"] = score
    if mode == "failed":
        after["examples"][0]["executions"] = [{"status": "failed"}]
    elif mode == "missing_input":
        del after["examples"][0]["public_input"]
    elif mode == "changed_input":
        after["examples"][0]["public_input"] = "different"
    row = compare_training_outputs(before, after)[0]
    assert row["status"] == ("worse" if mode == "complete" else "unverified")
    assert row["correct_to_incorrect"] == (mode == "complete")
    before["batch"]["split"] = "selection"
    with pytest.raises(ValueError, match="training batch"):
        compare_training_outputs(before, after)


def evidence(outputs):
    return {
        "evidence_ids": [f"ref/{i}" for i in range(len(outputs))],
        "examples": [
            {"task_id": "task", "public_input": {"text": "same"}, "output": value}
            for value in outputs
        ],
    }


def check(ref="ref/0", kind="repair", expected="fixed"):
    return {"evidence_id": ref, "kind": kind, "path": ["output"], "expected": expected}


def test_repeated_task_occurrences_are_not_confused():
    checks = bind_checks([check("ref/1")], evidence(["wrong", "wrong"]), ["ref/1"])
    result = assess_checks(checks, evidence(["fixed", "wrong"]))
    assert result["status"] == "unfulfilled"
    assert result["checks"][0]["actual"] == "wrong"


def test_partial_repair_and_regression_are_separate():
    checks = bind_checks([check(), check("ref/1")], evidence(["bad", "bad"]), ["ref/0", "ref/1"])
    assert assess_checks(checks, evidence(["fixed", "bad"]))["status"] == "partial"
    checks = bind_checks(
        [check(), check("ref/1", "preserve", "good")], evidence(["bad", "good"]), ["ref/0", "ref/1"]
    )
    result = assess_checks(checks, evidence(["fixed", "bad"]))
    assert result["status"] == "regressed"
    assert result["requires_repair"]


@pytest.mark.parametrize("mode", ["missing", "failed", "input_changed", "output_absent"])
def test_incomplete_or_noncomparable_is_unverified(mode):
    checks = bind_checks([check()], evidence(["bad"]), ["ref/0"])
    measured = evidence(["fixed"])
    example = measured["examples"][0]
    if mode == "missing":
        measured["examples"] = []
    elif mode == "failed":
        example["executions"] = [{"status": "failed"}]
    elif mode == "input_changed":
        example["public_input"] = {"text": "different"}
    else:
        del example["output"]
    assert assess_checks(checks, measured)["status"] == "unverified"


def test_no_promises_is_not_a_success_and_gold_is_not_checkable():
    assert assess_checks([], evidence(["fixed"]))["status"] == "unverified"
    for path in (["target"], ["public_input", "text"], ["training_guidance"]):
        with pytest.raises(ValueError, match="outputs"):
            bind_checks([{**check(), "path": path}], evidence(["bad"]), ["ref/0"])
    with pytest.raises(ValueError, match="diagnosed"):
        bind_checks([check()], evidence(["bad"]), ["other"])
    with pytest.raises(ValueError, match="Preservation"):
        bind_checks([check(kind="preserve")], evidence(["bad"]), ["ref/0"])

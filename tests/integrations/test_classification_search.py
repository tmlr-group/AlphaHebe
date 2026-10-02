import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
    compact_classification_feedback,
)
from alphahebe.search.batches import SearchBatch


def examples():
    return [
        LabeledExample(str(i), {"input": i}, label, {"human_rationale": "private-note"})
        for i, label in enumerate(["a", "b", "b", "b"])
    ]


def make(execute, **kwargs):
    return RepeatedClassificationTrials(
        examples(), classes=("a", "b"), execute=execute, candidate_digest=digest, **kwargs
    )


def test_repeats_and_balanced_population_score_and_input_isolation():
    seen = []

    def execute(candidate, public, *, execution_id, timeout_s):
        assert set(public) == {"input"}
        assert "private-note" not in str((candidate, public))
        seen.append(execution_id)
        public["mutated"] = True
        return {"prediction": "b", "evidence": {"actual_request": "synthetic"}}

    runner = make(execute)
    result = runner.run(
        {},
        candidate_id="c",
        parent_id=None,
        timeout_s=1,
        batch=SearchBatch("selection", ("0", "1", "2", "3")),
    )
    assert len(seen) == len(set(seen)) == 12
    assert result.score == pytest.approx(0.5)
    assert "private-note" not in str(result.diagnostics)
    assert runner.reports[0]["metrics"]["accuracy"] == 0.75
    assert runner.reports[0]["metrics"]["balanced_accuracy"] == 0.5
    assert all(set(e.public_input) == {"input"} for e in runner.examples.values())


def test_training_feedback_preserves_repetitions_and_guidance():
    def execute(candidate, public, *, execution_id, timeout_s):
        prediction = "a" if execution_id.endswith("repeat-0") else "b"
        return {"prediction": prediction, "evidence": {"id": execution_id}}

    result = make(execute).run(
        {}, candidate_id="c", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0", "0"))
    )
    rows = result.diagnostics["examples"]
    assert len(rows) == 2
    assert rows[0]["agreement"] == pytest.approx(1 / 3)
    assert rows[0]["training_guidance"]["human_rationale"] == "private-note"
    assert rows[0]["executions"] != rows[1]["executions"]


@pytest.mark.parametrize(
    "outcome",
    [
        {"prediction": "unknown", "evidence": {}},
        {"prediction": "a", "evidence": {}, "error": "failed"},
        {"prediction": "a", "evidence": {}, "status": "failed"},
    ],
)
def test_failures_are_not_scores(outcome):
    runner = make(lambda *a, **k: outcome)
    with pytest.raises(ValueError):
        runner.run(
            {}, candidate_id="c", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0",))
        )
    assert runner.reports == []


def test_missing_validation_identity_rejected_before_execution():
    runner = make(lambda *a, **k: pytest.fail("Must not execute"))
    with pytest.raises(ValueError, match="Unknown"):
        runner.measure({}, ("validation-0",), execution_id="v", timeout_s=1)


def test_callback_exception_is_not_swallowed():
    def execute(*args, **kwargs):
        raise TimeoutError("model unavailable")

    with pytest.raises(TimeoutError):
        make(execute).measure({}, ("0",), execution_id="v", timeout_s=1)


def test_compact_feedback_preserves_repair_contract_without_transport_duplicates():
    from alphahebe.evidence.repair import assess_checks, bind_checks, compare_training_outputs

    def execute(candidate, public, **kwargs):
        return {
            "prediction": candidate["prediction"],
            "evidence": {
                "result": {"conclusion": candidate["prediction"]},
                "calls": [
                    {
                        "service": "model",
                        "status": "complete",
                        "text": "actual reason",
                        "result": {"decision": candidate["prediction"]},
                        "raw_output": "exact output",
                        "messages": ["duplicated transport"],
                    }
                ],
            },
        }

    runner = make(execute, repeats=1)
    before = compact_classification_feedback(
        runner.run(
            {"prediction": "a"},
            candidate_id="parent",
            parent_id=None,
            timeout_s=1,
            batch=SearchBatch("train", ("0",)),
        )
    )
    after = compact_classification_feedback(
        runner.run(
            {"prediction": "b"},
            candidate_id="changed",
            parent_id="parent",
            timeout_s=1,
            batch=SearchBatch("train", ("0",)),
        )
    )
    checks = bind_checks(
        [
            {
                "evidence_id": "parent/occurrence-0",
                "kind": "preserve",
                "path": ["executions", "0", "prediction"],
                "expected": "a",
            }
        ],
        before,
        before["evidence_ids"],
    )
    assert assess_checks(checks, after)["status"] == "regressed"
    assert compare_training_outputs(before, after)[0]["correct_to_incorrect"]
    assert "duplicated transport" not in str(before)
    compact_call = before["examples"][0]["executions"][0]["evidence"]["calls"][0]
    assert compact_call["response"] == {"decision": "a"}
    assert compact_call["raw_output"] == "exact output"
    assert compact_call["response_text"] == "actual reason"
    assert before["examples"][0]["training_guidance"]["human_rationale"] == "private-note"
    selection = compact_classification_feedback(
        runner.run(
            {"prediction": "a"},
            candidate_id="selection",
            parent_id=None,
            timeout_s=1,
            batch=SearchBatch("selection", ("0",)),
        )
    )
    assert "examples" not in selection
    assert "private-note" not in str(selection)

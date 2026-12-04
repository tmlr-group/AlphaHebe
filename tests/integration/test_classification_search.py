import copy

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
    compact_classification_feedback,
)
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch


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


@pytest.mark.parametrize(
    "evidence", [{"id": "observed"}, {}, [], [1, "fact"], "reply", 7, False, None]
)
def test_compact_feedback_preserves_generic_json_without_inventing_trace(evidence):
    from alphahebe.optimization.evidence.changes import compare_execution_steps

    runner = make(lambda *a, **k: {"prediction": "a", "evidence": evidence}, repeats=1)
    measured = runner.run(
        {}, candidate_id="parent", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0",))
    )
    original = copy.deepcopy(dict(measured.diagnostics))
    projected = compact_classification_feedback(measured)
    row = projected["examples"][0]
    assert row["executions"][0] == {"prediction": "a", "evidence": {"observation": evidence}}
    assert "results" not in row["summary"]
    assert row["public_input"] == {"input": 0}
    assert row["target"] == "a"
    assert row["training_guidance"] == {"human_rationale": "private-note"}
    assert row["agreement"] == 1
    assert compare_execution_steps(row, row, {})["comparable"]
    assert projected["evidence_ids"] == ["parent/occurrence-0"]
    assert dict(measured.diagnostics) == original
    row["executions"][0]["evidence"]["detached"] = True
    assert dict(measured.diagnostics) == original
    selection = compact_classification_feedback(
        runner.run(
            {},
            candidate_id="selection",
            parent_id=None,
            timeout_s=1,
            batch=SearchBatch("selection", ("0",)),
        )
    )
    assert "examples" not in selection
    assert "private-note" not in str(selection)


@pytest.mark.parametrize("evidence", [{"result": None}, {"calls": []}])
def test_compact_feedback_keeps_partial_structured_evidence_explicit(evidence):
    measured = make(lambda *a, **k: {"prediction": "a", "evidence": evidence}, repeats=1).run(
        {}, candidate_id="parent", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0",))
    )
    projected = compact_classification_feedback(measured)
    row = projected["examples"][0]
    assert row["executions"][0]["evidence"] == evidence
    assert ("results" in row["summary"]) == ("result" in evidence)
    if "result" in evidence:
        assert row["summary"]["results"] == [None]


def test_compact_feedback_retains_partial_call_facts_without_request_duplicates():
    evidence = {
        "calls": [{"id": "partial-call", "messages": ["rendered input"]}, "opaque-call"],
        "metadata": {"trace_id": "observed"},
    }
    measured = make(lambda *a, **k: {"prediction": "a", "evidence": evidence}, repeats=1).run(
        {}, candidate_id="parent", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0",))
    )
    projected = compact_classification_feedback(measured)["examples"][0]
    assert projected["executions"][0]["evidence"] == {
        "calls": [{"observation": {"id": "partial-call"}}, {"observation": "opaque-call"}],
        "observation": {"metadata": {"trace_id": "observed"}},
    }
    assert "rendered input" not in str(projected)
    retained = compact_classification_feedback(measured, retain_call_inputs=True)["examples"][0]
    assert retained["executions"][0]["evidence"]["calls"][0]["request"] == {
        "messages": ["rendered input"]
    }
    assert measured.diagnostics["examples"][0]["executions"][0]["evidence"] == evidence


def test_compact_feedback_keeps_mixed_repeat_results_and_generic_repair_paths():
    from alphahebe.optimization.evidence.repair import assess_checks, bind_checks

    def execute(candidate, public, *, execution_id, timeout_s):
        evidence = {"result": None} if execution_id.endswith("repeat-0") else {"id": "observed"}
        return {"prediction": "a", "evidence": evidence}

    measured = make(execute, repeats=2).run(
        {}, candidate_id="parent", parent_id=None, timeout_s=1, batch=SearchBatch("train", ("0",))
    )
    projected = compact_classification_feedback(measured)
    row = projected["examples"][0]
    assert "results" not in row["summary"]
    assert row["executions"][0]["evidence"] == {"result": None}
    assert row["executions"][1]["evidence"] == {"observation": {"id": "observed"}}
    checks = bind_checks(
        [
            {
                "evidence_id": "parent/occurrence-0",
                "kind": "preserve",
                "path": ["executions", "1", "evidence", "observation", "id"],
                "expected": "observed",
            }
        ],
        projected,
        projected["evidence_ids"],
    )
    assert assess_checks(checks, projected)["status"] == "passed"


def test_compact_feedback_preserves_repair_contract_without_transport_duplicates():
    from alphahebe.optimization.evidence.repair import (
        assess_checks,
        bind_checks,
        compare_training_outputs,
    )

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
    assert "request" not in compact_call
    assert before["examples"][0]["summary"]["results"] == [{"conclusion": "a"}]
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

import hashlib
import json

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization.math_continuation import read_partial_block
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes


def fixture_block(path):
    artifact = "a" * 64
    receipts = []
    result_digests = {}
    for index in range(1, 4):
        evidence = {
            "candidate_id": f"baseline-solve-{index}",
            "artifact_digest": artifact,
            "status": "failed" if index == 3 else "complete",
            "trajectory_refs": [],
        }
        if index < 3:
            execution = str(index) * 32
            evidence.update(trajectory_refs=["diana://" + execution], evaluator_digest="b" * 64)
            evidence["execution_digest"] = hashlib.sha256(
                canonical_bytes(
                    {
                        "artifact": artifact,
                        "evaluator": evidence["evaluator_digest"],
                        "execution_id": execution,
                    }
                )
            ).hexdigest()
            result_path = path / f"round-{index:03d}" / execution / "result.json"
            result_path.parent.mkdir(parents=True)
            result_path.write_text(json.dumps({"records": [{"score": index}]}))
            result_digests[str(index)] = hashlib.sha256(result_path.read_bytes()).hexdigest()
        receipts.append({"round": index, "evidence": evidence})
    (path / "rounds.json").write_text(json.dumps(receipts))
    return {
        "schema": "alphahebe.math-block-continuation.v1",
        "rounds_digest": digest(receipts),
        "result_digests": result_digests,
        "consumed": 3,
    }, artifact


def test_restore_retains_consumed_failure_without_inventing_a_row(tmp_path):
    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    assert [row["score"] for row in rows] == [1, 2]
    assert [r["evidence"]["status"] for r in receipts] == ["complete", "complete", "failed"]


def test_restore_rejects_changed_receipt_or_result(tmp_path):
    binding, artifact = fixture_block(tmp_path)
    result = next(tmp_path.glob("round-001/*/result.json"))
    result.write_text('{"records": []}')
    with pytest.raises(ValueError, match="result changed"):
        read_partial_block(tmp_path, binding, candidate_id="baseline", artifact_digest=artifact)
    (tmp_path / "rounds.json").write_text("[]")
    with pytest.raises(ValueError, match="receipts changed"):
        read_partial_block(tmp_path, binding, candidate_id="baseline", artifact_digest=artifact)


def test_continuation_replays_new_rounds_without_duplicate_dispatch(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    calls = []

    def solve(index, continuation):
        calls.append(index)
        return {
            "evidence": {
                "candidate_id": f"baseline-solve-{index}",
                "artifact_digest": artifact,
                "status": "complete",
            },
            "result": {
                "records": [
                    {"task_id": "fixture", "score": index, "correct": True, "predicted": str(index)}
                ]
            },
        }

    path = tmp_path / "continuation.json"
    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=solve,
    )
    first = continue_math_rounds(SearchJournal(path, binding), **kwargs)
    assert calls == [4, 5] and len(first["receipts"]) == 5 and len(first["rows"]) == 4
    calls.clear()
    second = continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)
    assert calls == [] and second == first


def test_continuation_refuses_to_repeat_pending_new_solve(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    path = tmp_path / "continuation.json"

    def interrupt(index, continuation):
        raise RuntimeError("unknown effect")

    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=interrupt,
    )
    with pytest.raises(RuntimeError, match="unknown effect"):
        continue_math_rounds(SearchJournal(path, binding), **kwargs)
    with pytest.raises(RuntimeError, match="unresolved"):
        continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)


def test_failed_new_round_is_consumed_and_never_retried(tmp_path):
    from alphahebe.integrations.diana.optimization.math_continuation import continue_math_rounds
    from alphahebe.runs.search_journal import SearchJournal

    binding, artifact = fixture_block(tmp_path)
    rows, receipts = read_partial_block(
        tmp_path, binding, candidate_id="baseline", artifact_digest=artifact
    )
    for row in rows:
        row.update(task_id="fixture", correct=False, predicted=None)
    calls = []

    def failed(index, continuation):
        calls.append(index)
        return {
            "evidence": {
                "candidate_id": f"baseline-solve-{index}",
                "artifact_digest": artifact,
                "status": "failed",
            },
            "result": None,
        }

    path = tmp_path / "continuation.json"
    kwargs = dict(
        candidate_id="baseline",
        task_id="fixture",
        artifact_digest=artifact,
        total_rounds=5,
        prior_rows=rows,
        prior_receipts=receipts,
        run_round=failed,
    )
    with pytest.raises(RuntimeError, match="slot remains consumed"):
        continue_math_rounds(SearchJournal(path, binding), **kwargs)
    with pytest.raises(RuntimeError, match="slot remains consumed"):
        continue_math_rounds(SearchJournal(path, binding, resume=True), **kwargs)
    assert calls == [4]


def test_math_report_keeps_failed_slot_without_a_score(tmp_path):
    from types import SimpleNamespace

    from alphahebe.integrations.diana.optimization.math_evolution import math_report

    block = tmp_path / "block" / "continuation-v1"
    block.mkdir(parents=True)
    rows = [
        {"score": 1, "correct": True, "predicted": "one"},
        {"score": 2, "correct": True, "predicted": "two"},
    ]
    receipts = [
        {"round": i, "evidence": {"status": status, "cost": {"wall_seconds": 1}}}
        for i, status in enumerate(["complete", "failed", "complete"], 1)
    ]
    result = {"math_rounds": rows, "round_receipts": receipts}
    (block / "result.json").write_text(json.dumps(result))
    ref = "block/continuation-v1"
    evidence = SimpleNamespace(
        trajectory_refs=(f"diana://{ref}",),
        execution_digest=digest({"block": ref, "result": result}),
    )
    report = math_report(SimpleNamespace(root=tmp_path), {"baseline": evidence}, tmp_path)
    assert report["solves"] == 3
    assert report["curve"][1]["status"] == "failed"
    assert report["curve"][1]["score"] is None and report["curve"][1]["valid"] is None
    assert report["curve"][2]["solve"] == 3

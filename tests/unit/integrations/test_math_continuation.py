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

"""Read an interrupted math block without re-executing its consumed rounds."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes


def read_partial_block(block: Path, binding: dict, *, candidate_id: str, artifact_digest: str):
    """Validate a frozen block and return its completed rows and consumed receipts.

    The operator binds the original receipt and each result file before recovery.
    Failed rounds count against the block but never acquire invented scores.
    """
    if set(binding) != {"schema", "rounds_digest", "result_digests", "consumed"}:
        raise ValueError("Invalid partial math block binding")
    if binding["schema"] != "alphahebe.math-block-continuation.v1":
        raise ValueError("Unsupported partial math block binding")
    receipts = json.loads((block / "rounds.json").read_text())
    if digest(receipts) != binding["rounds_digest"]:
        raise ValueError("Partial math receipts changed")
    consumed = binding["consumed"]
    if type(consumed) is not int or consumed < 1 or consumed != len(receipts):
        raise ValueError("Partial math consumed count changed")
    if [item.get("round") for item in receipts] != list(range(1, consumed + 1)):
        raise ValueError("Partial math rounds are not contiguous")
    if [item["evidence"]["status"] for item in receipts] != ["complete"] * (consumed - 1) + [
        "failed"
    ]:
        raise ValueError("Partial math block requires a terminal failed round")
    results = binding["result_digests"]
    if not isinstance(results, dict) or set(results) != {str(i) for i in range(1, consumed)}:
        raise ValueError("Partial math result bindings are incomplete")
    rows = []
    for item in receipts:
        index, evidence = item["round"], item["evidence"]
        if evidence["candidate_id"] != f"{candidate_id}-solve-{index}":
            raise ValueError("Partial math candidate identity changed")
        if evidence["artifact_digest"] != artifact_digest:
            raise ValueError("Partial math artifact identity changed")
        if index == consumed:
            continue
        refs = [ref for ref in evidence["trajectory_refs"] if ref.startswith("diana://")]
        if len(refs) != 1 or not re.fullmatch(r"diana://[0-9a-f]{32}", refs[0]):
            raise ValueError("Partial math execution reference changed")
        execution_id = refs[0][8:]
        path = block / f"round-{index:03d}" / execution_id / "result.json"
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != results[str(index)]:
            raise ValueError("Partial math result changed")
        expected_execution = hashlib.sha256(
            canonical_bytes(
                {
                    "artifact": artifact_digest,
                    "evaluator": evidence["evaluator_digest"],
                    "execution_id": execution_id,
                }
            )
        ).hexdigest()
        if evidence["execution_digest"] != expected_execution:
            raise ValueError("Partial math execution identity changed")
        result = json.loads(raw)
        if len(result["records"]) != 1:
            raise ValueError("Partial math result cardinality changed")
        rows.append(result["records"][0])
    return rows, receipts


def continue_math_rounds(
    journal,
    *,
    candidate_id: str,
    task_id: str,
    artifact_digest: str,
    total_rounds: int,
    prior_rows: list,
    prior_receipts: list,
    run_round,
):
    """Execute only unconsumed slots; a pending external round is never repeated.

    The caller owns the original run lock and creates a distinct identity-bound
    journal for this continuation. A failed new round remains consumed and stops
    recovery; an interrupted dispatch requires its own explicit reconciliation.
    """
    import copy
    import math

    consumed = len(prior_receipts)
    if type(total_rounds) is not int or not consumed < total_rounds:
        raise ValueError("Math continuation has no remaining rounds")
    if len(prior_rows) != sum(r["evidence"]["status"] == "complete" for r in prior_receipts):
        raise ValueError("Math continuation rows differ from completed receipts")
    rows, receipts = copy.deepcopy(prior_rows), copy.deepcopy(prior_receipts)
    best = None

    def consider(row):
        nonlocal best
        if row["task_id"] != task_id or row.get("sample_index", 0) != 0:
            raise ValueError("Math continuation task/sample changed")
        score = float(row["score"])
        if not math.isfinite(score):
            raise ValueError("Math continuation score must be finite")
        if (
            row.get("correct") is True
            and row.get("predicted")
            and (best is None or score > float(best["score"]))
        ):
            best = row

    for row in rows:
        consider(row)
    for index in range(consumed + 1, total_rounds + 1):
        continuation = {
            "task_id": task_id,
            "source": best["predicted"] if best else None,
            "score": float(best["score"] if best else rows[-1]["score"]),
            "correct": best is not None,
        }
        request = {
            "kind": "math_round",
            "round": index,
            "candidate_id": candidate_id,
            "artifact_digest": artifact_digest,
            "continuation": continuation,
        }
        outcome = journal.call(
            request,
            lambda index=index, continuation=continuation: run_round(
                index, copy.deepcopy(continuation)
            ),
        )
        if not isinstance(outcome, dict) or set(outcome) != {"evidence", "result"}:
            raise ValueError("Math continuation requires evidence and result")
        evidence, result = outcome["evidence"], outcome["result"]
        if evidence["candidate_id"] != f"{candidate_id}-solve-{index}":
            raise ValueError("Math continuation candidate identity changed")
        if evidence["artifact_digest"] != artifact_digest:
            raise ValueError("Math continuation artifact identity changed")
        receipts.append({"round": index, "evidence": evidence})
        if evidence["status"] != "complete" or result is None:
            raise RuntimeError(f"Math continuation solve {index} failed; slot remains consumed")
        if len(result["records"]) != 1:
            raise ValueError("Math continuation requires one task/sample result")
        row = result["records"][0]
        consider(row)
        rows.append(row)
    journal.finish()
    return {"rows": rows, "receipts": receipts, "best": best}

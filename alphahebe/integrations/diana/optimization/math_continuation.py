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

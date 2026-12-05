"""Read an interrupted math block without re-executing its consumed rounds."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes


def read_partial_block(
    block: Path, binding: dict, *, candidate_id: str, artifact_digest: str, total_rounds=None
):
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
    statuses = [item["evidence"]["status"] for item in receipts]
    exhausted = consumed == total_rounds and statuses == ["failed"] * consumed
    if not exhausted and statuses != ["complete"] * (consumed - 1) + ["failed"]:
        raise ValueError("Partial math block requires a terminal failed round")
    results = binding["result_digests"]
    completed = {
        str(item["round"]) for item in receipts if item["evidence"]["status"] == "complete"
    }
    if not isinstance(results, dict) or set(results) != completed:
        raise ValueError("Partial math result bindings are incomplete")
    rows = []
    for item in receipts:
        index, evidence = item["round"], item["evidence"]
        if evidence["candidate_id"] != f"{candidate_id}-solve-{index}":
            raise ValueError("Partial math candidate identity changed")
        if evidence["artifact_digest"] != artifact_digest:
            raise ValueError("Partial math artifact identity changed")
        if evidence["status"] == "failed":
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
    on_progress=None,
    initial_continuation=None,
    recover_failures=False,
):
    """Execute only unconsumed slots; a pending external round is never repeated.

    The caller owns the original run lock and creates a distinct identity-bound
    journal for this continuation. A failed new round remains consumed and stops
    recovery; an interrupted dispatch requires its own explicit reconciliation.
    """
    import copy
    import math

    consumed = len(prior_receipts)
    if type(total_rounds) is not int or not consumed <= total_rounds:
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
        continuation = (
            {
                "task_id": task_id,
                "source": best["predicted"] if best else None,
                "score": float(best["score"] if best else rows[-1]["score"]),
                "correct": best is not None,
            }
            if rows
            else None
        )
        if initial_continuation is not None and (
            best is None or initial_continuation["score"] >= float(best["score"])
        ):
            continuation = copy.deepcopy(initial_continuation)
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
        if evidence["status"] != "complete":
            if on_progress is not None:
                on_progress(copy.deepcopy(receipts[consumed:]))
            if recover_failures and evidence["status"] == "failed":
                continue
            raise RuntimeError(f"Math continuation solve {index} failed; slot remains consumed")
        if result is None:
            raise ValueError("Completed math continuation has no result")
        if len(result["records"]) != 1:
            raise ValueError("Math continuation requires one task/sample result")
        row = result["records"][0]
        consider(row)
        rows.append(row)
        if on_progress is not None:
            on_progress(copy.deepcopy(receipts[consumed:]))
    journal.finish()
    return {"rows": rows, "receipts": receipts, "best": best}


def validate_continuation_progress(path: Path, journal, consumed: int) -> None:
    """Refuse progress that is not backed by completed continuation calls."""
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Math continuation progress is not an owned file")
    if not path.exists():
        return
    receipts = json.loads(path.read_text())
    if not isinstance(receipts, list) or len(receipts) > len(journal.state["calls"]):
        raise ValueError("Math continuation progress lacks journal evidence")
    for offset, receipt in enumerate(receipts):
        call = journal.state["calls"][offset]
        index = consumed + offset + 1
        if (
            call["status"] != "complete"
            or call["request"].get("round") != index
            or receipt.get("round") != index
            or digest(receipt.get("evidence")) != digest(call["result"].get("evidence"))
        ):
            raise ValueError("Math continuation progress lacks journal evidence")


def write_continuation_progress(path: Path, receipts: list) -> None:
    """Atomically extend a derived receipt prefix without discarding history."""
    from alphahebe._internal.json_file import write_json

    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Math continuation progress is not an owned file")
    if path.exists():
        previous = json.loads(path.read_text())
        if not isinstance(previous, list):
            raise ValueError("Math continuation progress is invalid")
        shared = min(len(previous), len(receipts))
        if digest(previous[:shared]) != digest(receipts[:shared]):
            raise ValueError("Math continuation progress changed")
        if len(previous) >= len(receipts):
            return
    write_json(path, receipts)


def pending_search_request(calls: list) -> dict:
    """Identify a final unresolved search while retaining all completed history."""
    if (
        not calls
        or any(call.get("status") != "complete" for call in calls[:-1])
        or calls[-1].get("status") != "pending"
    ):
        raise ValueError("Math recovery requires one final pending original search")
    request = calls[-1].get("request")
    if (
        not isinstance(request, dict)
        or request.get("authority") != "search"
        or not isinstance(request.get("candidate_id"), str)
    ):
        raise ValueError("Math recovery search request changed")
    return request


def validate_replayable_method_history(path: Path, identity: dict) -> None:
    """Require an intact, nonterminal method history with no unknown dispatches."""
    saved = json.loads(path.read_text())
    state = saved["state"]
    if (
        saved["digest"] != digest(state)
        or digest(state["identity"]) != digest(identity)
        or "terminal" in state
        or not isinstance(state["calls"], list)
        or any(call.get("status") != "complete" for call in state["calls"])
    ):
        raise ValueError("Math recovery method history is not replayable")


def _matches_recorded_search_epoch(private, envelope, old_identity, candidate_id):
    """A later failed block may belong to an already authorized repair epoch."""
    from alphahebe.integrations.diana.optimization.identity_transition import (
        validate_continuation_identity,
    )

    def matches(identity):
        return digest(envelope) == digest(
            {
                **identity["search"],
                "authority": "search",
                "candidate_id": candidate_id,
            }
        )

    if matches(old_identity):
        return True
    paths = sorted(private.glob("math-recovery-v*.json")) + sorted(
        private.glob("code-transition-v1*.json")
    )
    for path in paths:
        if path.is_symlink():
            raise ValueError("Recovery epoch record cannot be a symlink")
        record = json.loads(path.read_text())
        if digest(record["old_identity"]) != digest(old_identity):
            raise ValueError("Recorded recovery epoch belongs to another run identity")
        binding = record["binding"]
        transition = binding.get("transition", binding)
        validate_continuation_identity(old_identity, record["new_identity"], transition)
        if matches(record["new_identity"]):
            return True
    return False


def recover_failed_math_block(
    *, private, repository, run_id, version, executor, journal, old_identity, new_identity, binding
):
    """Create one linked continuation and prepare the original journal receipt.

    The caller must hold the original run lock. Unknown per-round effects remain
    pending in the continuation journal and cannot be repeated here.
    """
    import shutil
    from dataclasses import asdict

    from alphahebe._internal.json_file import write_json
    from alphahebe.integrations.diana.optimization.identity_transition import (
        validate_continuation_identity,
    )
    from alphahebe.integrations.diana.optimization.optimize import _plain_mapping
    from alphahebe.runs.search_journal import SearchJournal

    expected = {"schema", "transition", "original_execution_id", "block_id", "partial", "resource"}
    if not isinstance(binding, dict) or set(binding) != expected:
        raise ValueError("Invalid math recovery binding")
    schema = binding["schema"]
    if schema not in {"alphahebe.math-recovery.v1", "alphahebe.math-recovery.v2"}:
        raise ValueError("Unsupported math recovery binding")
    validate_continuation_identity(old_identity, new_identity, binding["transition"])
    resource = binding["resource"]
    if resource is None and schema.endswith("v2"):
        pass  # No resource change: the original Podman settings stay authoritative.
    elif not isinstance(resource, dict) or set(resource) != {
        "schema",
        "old_pids_limit",
        "old_limit_evidence",
        "new_pids_limit",
        "init",
        "wrapper_sha256",
        "comparability",
    }:
        raise ValueError("Invalid math recovery resource binding")
    elif (
        resource["schema"] != "alphahebe.math-podman-safety.v1"
        or resource["old_pids_limit"] is not None
        or not isinstance(resource["old_limit_evidence"], str)
        or not resource["old_limit_evidence"].strip()
        or resource["new_pids_limit"] != 1024
        or resource["init"] is not True
        or not isinstance(resource["comparability"], str)
        or not resource["comparability"].strip()
    ):
        raise ValueError("Unsupported math recovery resource change")
    if resource is not None:
        binary = shutil.which("podman")
        if (
            binary is None
            or hashlib.sha256(Path(binary).read_bytes()).hexdigest() != resource["wrapper_sha256"]
        ):
            raise ValueError("Math recovery resource wrapper changed")
    block_id = binding["block_id"]
    if not isinstance(block_id, str) or not re.fullmatch(r"[0-9a-f]{32}", block_id):
        raise ValueError("Invalid math recovery block identity")
    block = executor.root / block_id
    if (
        block.is_symlink()
        or not block.is_dir()
        or block.resolve().parent != executor.root.resolve()
    ):
        raise ValueError("Math recovery block is not the original owned directory")
    calls = journal.state["calls"]
    record_path = private / (
        f"math-recovery-v2-{block_id}.json" if schema.endswith("v2") else "math-recovery-v1.json"
    )
    record = {"binding": binding, "old_identity": old_identity, "new_identity": new_identity}
    if schema.endswith("v2"):
        if record_path.exists():
            saved = json.loads(record_path.read_text())
            if any(digest(saved.get(key)) != digest(value) for key, value in record.items()):
                raise ValueError("Math recovery record changed")
            index = saved.get("search_index")
            if type(index) is not int or index < 0 or index >= len(calls):
                raise ValueError("Math recovery search history changed")
            if any(call.get("status") != "complete" for call in calls[:index]):
                raise ValueError("Math recovery search history changed")
            if calls[index].get("status") not in {"pending", "complete"}:
                raise ValueError("Math recovery search history changed")
            request = calls[index]["request"]
            if digest(request) != saved.get("request_digest"):
                raise ValueError("Math recovery search request changed")
            record = saved
        else:
            request = pending_search_request(calls)
            validate_replayable_method_history(private / "method-calls.json", old_identity)
            record.update(search_index=len(calls) - 1, request_digest=digest(request))
    else:
        if not calls or calls[0]["status"] not in {"pending", "complete"}:
            raise ValueError("Math recovery requires the original search call")
        request = calls[0]["request"]
    candidate_id = request.get("candidate_id")
    if request.get("authority") != "search" or not isinstance(candidate_id, str):
        raise ValueError("Math recovery search request changed")
    trial_version = repository.get_version(request["version"])
    if request.get("digest") != trial_version.artifact_digest or (
        schema.endswith("v1") and trial_version.artifact_digest != version.artifact_digest
    ):
        raise ValueError("Math recovery search artifact changed")
    version = trial_version
    original = repository.get_execution(binding["original_execution_id"])
    if (
        original.run_id != run_id
        or original.status != "failed"
        or original.artifact_version_id != version.version_id
        or not _matches_recorded_search_epoch(
            private, _plain_mapping(original.envelope), old_identity, candidate_id
        )
        or not (
            (original.error or "").endswith("receipts: " + str(block))
            or original.error
            == "SearchNoSubmission: All math solve slots failed; no official score"
            and binding["partial"]["consumed"] == executor.rounds
            and not binding["partial"]["result_digests"]
        )
    ):
        raise ValueError("Math recovery does not match the failed original execution")
    read_partial_block(
        block,
        binding["partial"],
        candidate_id=candidate_id,
        artifact_digest=version.artifact_digest,
        total_rounds=executor.rounds,
    )
    if binding["partial"]["consumed"] > executor.rounds:
        raise ValueError("Math recovery has no remaining solve slots")
    if record_path.exists():
        if digest(json.loads(record_path.read_text())) != digest(record):
            raise ValueError("Math recovery record changed")
    else:
        if schema.endswith("v1"):
            if len(calls) != 1 or calls[0]["status"] != "pending":
                raise ValueError("Math recovery requires one pending original search")
            method = json.loads((private / "method-calls.json").read_text())
            if (
                method["digest"] != digest(method["state"])
                or digest(method["state"]["identity"]) != digest(old_identity)
                or method["state"]["calls"]
            ):
                raise ValueError("Math recovery requires an undispatched method journal")
        write_json(record_path, record)
    envelope = {**executor.identity, "authority": "search", "candidate_id": candidate_id}
    reservation = repository.reserve_execution(
        run_id=run_id,
        artifact_version_id=version.version_id,
        envelope=envelope,
        idempotency_key=("math-recovery-v2:" if schema.endswith("v2") else "math-recovery-v1:")
        + digest(binding),
        replay_of_execution_id=original.execution_id,
    )
    linked = reservation.execution
    if linked.status == "pending":
        continuation_path = private / (
            f"math-continuation-v2-{block_id}.json"
            if schema.endswith("v2")
            else "math-continuation-v1.json"
        )
        continuation_identity = {
            "binding": binding,
            "old_identity_digest": digest(old_identity),
            "new_identity_digest": digest(new_identity),
        }
        continuation = SearchJournal(
            continuation_path, continuation_identity, resume=continuation_path.exists()
        )
        evidence = executor.continue_block(
            repository.load_payload(version.version_id),
            candidate_id=candidate_id,
            block=block,
            binding=binding["partial"],
            journal=continuation,
        )
        raw = asdict(evidence)
        ref = repository.store_execution_evidence(linked.execution_id, raw)
        repository.finish_execution(
            linked.execution_id,
            status="complete" if evidence.status == "complete" else "failed",
            evidence_ref=ref,
            trajectory_refs=evidence.trajectory_refs,
            cost=asdict(evidence.cost),
            error=evidence.error,
        )
    elif linked.status == "complete" or (
        linked.status == "failed"
        and binding["partial"]["consumed"] == executor.rounds
        and not binding["partial"]["result_digests"]
        and linked.evidence_ref is not None
    ):
        raw = dict(repository.load_execution_evidence(linked.execution_id))
    else:
        raise RuntimeError("Linked math recovery failed; refusing to repeat it")
    owner = {
        "run_id": run_id,
        "authority": "search",
        "journal_identity": digest(journal.state["identity"]),
    }
    receipt_state = {
        "schema": "alphahebe.execution-receipt.v1",
        "owner": owner,
        "request": request,
        "result": raw,
    }
    receipt_path = journal.path.parent / f"{journal.path.stem}-receipts" / f"{digest(request)}.json"
    receipt = {"state": receipt_state, "digest": digest(receipt_state)}
    if receipt_path.exists():
        if digest(json.loads(receipt_path.read_text())) != digest(receipt):
            raise ValueError("Math recovery receipt changed")
    else:
        write_json(receipt_path, receipt)
    result = {
        "candidate_id": candidate_id,
        "original_execution_id": original.execution_id,
        "linked_execution_id": linked.execution_id,
    }
    linked_path = private / "linked-recoveries" / (digest(binding) + ".json")
    saved_link = {
        "binding_record": record_path.name,
        "binding_digest": digest(record),
        "result": result,
    }
    if linked_path.exists():
        if digest(json.loads(linked_path.read_text())) != digest(saved_link):
            raise ValueError("Linked recovery registration changed")
    else:
        write_json(linked_path, saved_link)
    return result

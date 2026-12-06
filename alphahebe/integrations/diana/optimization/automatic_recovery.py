"""Resume the original public experiment through its existing execution owner."""

from __future__ import annotations

import hashlib
import json
import os
import re
from copy import deepcopy
from importlib.resources import files
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json


def read_journal(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Recovery requires an original owned journal")
    saved = json.loads(path.read_text())
    if not isinstance(saved, dict) or saved.get("digest") != digest(saved.get("state")):
        raise ValueError("Recovery journal digest changed")
    return saved["state"]


def select_original_runtime(runtime: dict) -> str:
    """Explicitly select shipped trust for the original run, never guess a pin."""
    from alphahebe.integrations.diana.runtime.provenance import (
        RECOVERY_APPROVAL_ENV,
        verify_runtime,
    )

    if runtime.get("mode") != "verified":
        raise ValueError("Automatic recovery requires the original verified provider")
    matches = []
    for resource in files("alphahebe.integrations.diana").iterdir():
        if not resource.name.startswith("approval-") or not resource.name.endswith(".json"):
            continue
        record = json.loads(resource.read_text())
        if (
            record.get("pin", {}).get("commit") == runtime.get("commit")
            and record.get("pin", {}).get("repository") == runtime.get("repository")
            and digest(record.get("anchor")) == runtime.get("anchor_digest")
        ):
            matches.append(resource.name)
    if len(matches) != 1:
        raise ValueError("Original provider has no unique shipped recovery approval")
    previous = os.environ.get(RECOVERY_APPROVAL_ENV)
    os.environ[RECOVERY_APPROVAL_ENV] = matches[0]
    try:
        if digest(verify_runtime()) != digest(runtime):
            raise ValueError("Installed provider differs from the original frozen runtime")
    except BaseException:
        if previous is None:
            os.environ.pop(RECOVERY_APPROVAL_ENV, None)
        else:
            os.environ[RECOVERY_APPROVAL_ENV] = previous
        raise
    return matches[0]


def run_recovery(output: Path, *, preflight=False) -> dict:
    """Reuse the exact stored composition, then invoke the normal native runner.

    Current example defaults are deliberately not recompiled into old runs.
    The normal run lock, repository, identity and call journals remain owners.
    """
    from alphahebe.integrations.diana.optimization.optimize import run

    if output.is_symlink():
        raise ValueError("Recovery output cannot be a symlink")
    root = output.resolve()
    if (root / "experiment.json").exists():
        raise ValueError("Experiment is already complete; refusing to restart it")
    state = read_journal(root / "native/private/search-calls.json")
    execution_path = root / "execution-plan.json"
    if execution_path.is_symlink():
        raise ValueError("Recovery execution plan cannot be a symlink")
    execution = json.loads(execution_path.read_text())
    config = execution.get("configuration")
    if (
        execution.get("route") != "native"
        or not isinstance(config, dict)
        or config.get("method") != "meta_harness"
        or config.get("acceptance") != {"promotion": "disabled"}
        or digest(config) != state["identity"]["config_digest"]
    ):
        raise ValueError("Recovery requires the exact original public Meta-Harness composition")
    select_original_runtime(state["identity"]["search"]["runtime"])
    resolved = json.loads((root / "resolved-plan.json").read_text())
    result = run(
        config,
        root / "native",
        resume=True,
        recover=True,
        **({"recovery_preflight": True} if preflight else {}),
    )
    if preflight:
        return result
    report = {
        "schema": "alphahebe.unified-experiment-report.v1",
        "plan_digest": digest(resolved),
        "method": config["method"],
        "result": result,
    }
    write_json(root / "experiment.json", report)
    return report


def math_recovery_binding(private, repository, run_id, executor, old_identity, new_identity):
    """Bind one final failed block from original receipts under the run lock."""
    calls = read_journal(private / "search-calls.json")["calls"]
    if not calls or calls[-1].get("status") != "pending":
        return None
    if any(c.get("status") != "complete" for c in calls[:-1]):
        raise ValueError("Earlier search effects remain unresolved")
    request = calls[-1]["request"]
    originals = [
        e
        for e in repository.list_executions(run_id)
        if e.envelope.get("authority") == "search"
        and e.envelope.get("candidate_id") == request.get("candidate_id")
        and e.replay_of_execution_id is None
    ]
    if len(originals) != 1 or originals[0].status != "failed":
        raise ValueError("Math recovery requires a known terminal failed execution")
    original = originals[0]
    prefix = "receipts: "
    if prefix in (original.error or ""):
        block = Path(original.error.rsplit(prefix, 1)[1])
    elif original.error == "SearchNoSubmission: All math solve slots failed; no official score":
        block = _exhausted_math_block(executor, request)
    else:
        raise ValueError("Failed math execution has no original round receipts")
    if block.resolve().parent != executor.root.resolve() or block.is_symlink():
        raise ValueError("Math receipts are outside the original executor")
    receipts = json.loads((block / "rounds.json").read_text())
    results = {}
    for receipt in receipts:
        if receipt["evidence"]["status"] != "complete":
            continue
        refs = [x for x in receipt["evidence"]["trajectory_refs"] if x.startswith("diana://")]
        if len(refs) != 1:
            raise ValueError("Completed math round has no unique execution reference")
        path = block / f"round-{receipt['round']:03d}" / refs[0][8:] / "result.json"
        results[str(receipt["round"])] = hashlib.sha256(path.read_bytes()).hexdigest()
    transition = {
        "schema": "alphahebe.diana.code-transition.v1"
        if digest(old_identity) != digest(new_identity)
        else "alphahebe.diana.same-identity-continuation.v1",
        "old_identity_digest": digest(old_identity),
        "new_identity_digest": digest(new_identity),
    }
    return {
        "schema": "alphahebe.math-recovery.v2",
        "transition": transition,
        "original_execution_id": original.execution_id,
        "block_id": block.name,
        "partial": {
            "schema": "alphahebe.math-block-continuation.v1",
            "rounds_digest": digest(receipts),
            "result_digests": results,
            "consumed": len(receipts),
        },
        "resource": None,
    }


def _exhausted_math_block(executor, request):
    """Locate one fully spent block left uncommitted by older no-submission code."""
    matches = []
    for path in executor.root.glob("*/rounds.json"):
        block = path.parent
        if block.is_symlink() or path.is_symlink() or not re.fullmatch(r"[0-9a-f]{32}", block.name):
            continue
        receipts = json.loads(path.read_text())
        if len(receipts) != executor.rounds:
            continue
        if all(
            item.get("round") == index
            and item["evidence"].get("status") == "failed"
            and item["evidence"].get("candidate_id") == f"{request['candidate_id']}-solve-{index}"
            and item["evidence"].get("artifact_digest") == request["digest"]
            for index, item in enumerate(receipts, 1)
        ):
            matches.append(block)
    if len(matches) != 1:
        raise ValueError("Exhausted math execution has no unique bound receipt block")
    return matches[0]


def registered_recoveries(
    private: Path, old_identity: dict, *, repository=None, run_id=None
) -> list:
    """Load only links bound to retained, validated continuation records."""
    from alphahebe.integrations.diana.optimization.identity_transition import (
        validate_continuation_identity,
    )

    result = []
    for path in sorted((private / "linked-recoveries").glob("*.json")):
        if path.is_symlink():
            raise ValueError("Linked recovery registration cannot be a symlink")
        saved = json.loads(path.read_text())
        name = saved["binding_record"]
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Linked recovery record path changed")
        record = json.loads((private / name).read_text())
        if digest(record) != saved["binding_digest"] or record["old_identity"] != old_identity:
            raise ValueError("Linked recovery registration identity changed")
        validate_continuation_identity(
            record["old_identity"], record["new_identity"], record["binding"]["transition"]
        )
        result.append(saved["result"])
    legacy = private / "math-recovery-v1.json"
    if legacy.exists() and repository is not None:
        if legacy.is_symlink():
            raise ValueError("Legacy recovery record cannot be a symlink")
        record = json.loads(legacy.read_text())
        if record["old_identity"] != old_identity:
            raise ValueError("Legacy recovery identity changed")
        validate_continuation_identity(
            record["old_identity"], record["new_identity"], record["binding"]["transition"]
        )
        original = repository.get_execution(record["binding"]["original_execution_id"])
        candidate = original.envelope.get("candidate_id")
        if not any(item["candidate_id"] == candidate for item in result):
            matches = [
                item
                for item in repository.list_executions(run_id)
                if item.replay_of_execution_id == original.execution_id
            ]
            if (
                original.run_id != run_id
                or original.status != "failed"
                or len(matches) != 1
                or matches[0].status != "complete"
                or digest(deepcopy(dict(matches[0].envelope)))
                != digest(
                    {
                        **record["new_identity"]["search"],
                        "authority": "search",
                        "candidate_id": candidate,
                    }
                )
            ):
                raise ValueError("Legacy recovery requires its completed linked execution")
            result.append(
                {
                    "candidate_id": candidate,
                    "original_execution_id": original.execution_id,
                    "linked_execution_id": matches[0].execution_id,
                }
            )
    return result

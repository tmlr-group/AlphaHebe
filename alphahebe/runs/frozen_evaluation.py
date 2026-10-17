"""Identity-bound final evaluations; never an optimizer's training cache."""

from __future__ import annotations

import copy
import fcntl
import json
import uuid
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json


def _identity(value, name):
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name} must be an explicit nonempty JSON mapping")
    return json.loads(json.dumps(value, allow_nan=False))


class FrozenEvaluationCache:
    """Reuse only complete evaluations with identical execution and scoring identities.

    Runtime/evaluator identities must pin result-affecting code and configuration.
    The controller owns this directory; it must not be exposed to an optimizer.
    Interrupted/failed records require explicit reconciliation, not automatic retries.
    """

    def __init__(self, root, *, runtime_identity, evaluator_identity):
        self.root = Path(root)
        self.runtime = _identity(runtime_identity, "runtime_identity")
        self.evaluator = _identity(evaluator_identity, "evaluator_identity")

    def evaluate(
        self,
        *,
        artifact_digest,
        dataset_identity,
        sampling_identity,
        execution_id,
        execute,
        independent=False,
    ):
        if not isinstance(artifact_digest, str) or not artifact_digest.strip():
            raise ValueError("artifact_digest must be nonempty")
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be nonempty")
        if type(independent) is not bool or not callable(execute):
            raise ValueError("independent must be a boolean and execute must be callable")
        identity = {
            "schema": "alphahebe.frozen-evaluation.v1",
            "artifact_digest": artifact_digest,
            "runtime": copy.deepcopy(self.runtime),
            "evaluator": copy.deepcopy(self.evaluator),
            "dataset": _identity(dataset_identity, "dataset_identity"),
            "sampling": _identity(sampling_identity, "sampling_identity"),
            "independent_nonce": str(uuid.uuid4()) if independent else None,
        }
        key = digest(identity)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.root / (key + ".json")
        # Separate per-key locks allow different artifacts to evaluate concurrently.
        with (self.root / (key + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                entry = json.loads(path.read_text())
                if entry["identity"] != identity:
                    raise ValueError("Frozen evaluation identity mismatch")
                if entry["status"] != "complete":
                    raise RuntimeError("Frozen evaluation is incomplete; reconcile before reuse")
                if digest(entry["result"]) != entry["result_sha256"]:
                    raise ValueError("Frozen evaluation result digest mismatch")
                if entry["result"].get("status") != "complete":
                    raise ValueError("Frozen evaluation has no complete result")
                return {**copy.deepcopy(entry), "reused": True}
            entry = {"identity": identity, "execution_id": execution_id, "status": "pending"}
            write_json(path, entry)
            try:
                result = execute()
                if (
                    not isinstance(result, dict)
                    or result.get("status") != "complete"
                    or result.get("error")
                ):
                    raise ValueError(
                        "Frozen evaluator must explicitly return a complete JSON result"
                    )
                entry.update(
                    status="complete", result=copy.deepcopy(result), result_sha256=digest(result)
                )
            except BaseException as error:
                entry.update(status="failed", error_type=type(error).__name__)
                write_json(path, entry)
                raise
            write_json(path, entry)
            return {**copy.deepcopy(entry), "reused": False}

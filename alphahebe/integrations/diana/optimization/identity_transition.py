"""Validate an explicitly authorized, code-only recovery identity transition.

This validates a binding only; callers must durably record it under the run lock
and reconcile each pending effect before allowing a continuation.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def validate_code_transition(old: dict, new: dict, binding: dict) -> None:
    """Require an exact, pre-authorized pair and an implementation-only delta."""
    if set(binding) != {"schema", "old_identity_digest", "new_identity_digest"}:
        raise ValueError("Invalid recovery identity binding")
    if binding["schema"] != "alphahebe.diana.code-transition.v1":
        raise ValueError("Unsupported recovery identity binding")
    if binding["old_identity_digest"] != digest(old) or binding["new_identity_digest"] != digest(
        new
    ):
        raise ValueError("Recovery identity binding mismatch")
    try:
        old_code = old["search"]["implementation"]["code_digest"]
        new_code = new["search"]["implementation"]["code_digest"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing recovery implementation identity") from exc
    if not all(isinstance(x, str) and _SHA256.fullmatch(x) for x in (old_code, new_code)):
        raise ValueError("Invalid recovery implementation digest")
    if old_code == new_code:
        raise ValueError("Recovery requires a distinct implementation")
    normalized = copy.deepcopy(new)
    normalized["search"]["implementation"]["code_digest"] = old_code
    if digest(normalized) != digest(old):
        raise ValueError("Recovery identity includes a non-code change")


def bind_public_recovery(private: Path, old: dict, new: dict, binding: dict) -> None:
    """Record an exact transition while retaining the original journal identities.

    The caller holds the run lock. Only a local mock preflight may be pending.
    """
    validate_code_transition(old, new, binding)
    record_path = private / "code-transition-v1.json"
    record = {"binding": binding, "old_identity": old, "new_identity": new}
    if record_path.exists():
        previous = json.loads(record_path.read_text())
        if digest(previous) == digest(record):
            return
        # A later repaired implementation must not overwrite the first epoch.
        validate_code_transition(
            previous["old_identity"], previous["new_identity"], previous["binding"]
        )
        if digest(previous["old_identity"]) != digest(old):
            raise ValueError("Recovery transition history changed")
        record_path = private / ("code-transition-v1-" + digest(binding) + ".json")
        if record_path.exists():
            if digest(json.loads(record_path.read_text())) != digest(record):
                raise ValueError("Recovery transition record changed")
            return
    for name in ("search-calls.json", "method-calls.json"):
        saved = json.loads((private / name).read_text())
        state = saved["state"]
        if saved["digest"] != digest(state) or digest(state["identity"]) != digest(old):
            raise ValueError("Recovery journal identity or digest changed")
        pending = [i for i, call in enumerate(state["calls"]) if call["status"] != "complete"]
        if name == "search-calls.json" and pending:
            raise ValueError("Recovery search effect is unresolved")
        if (
            name == "method-calls.json"
            and pending
            and (
                pending != [len(state["calls"]) - 1]
                or state["calls"][-1]["status"] != "pending"
                or state["calls"][-1]["request"].get("kind") not in {"candidate_effect", "proposal"}
            )
        ):
            raise ValueError("Recovery requires a replayable method history")
    write_json(record_path, record)


def validate_continuation_identity(old: dict, new: dict, binding: dict) -> None:
    """An unchanged runtime may continue known consumed slots without an upgrade."""
    if binding.get("schema") != "alphahebe.diana.same-identity-continuation.v1":
        validate_code_transition(old, new, binding)
        return
    if (
        set(binding) != {"schema", "old_identity_digest", "new_identity_digest"}
        or digest(old) != digest(new)
        or binding["old_identity_digest"] != digest(old)
        or binding["new_identity_digest"] != digest(new)
    ):
        raise ValueError("Unchanged-runtime continuation identity differs")

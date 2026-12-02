"""Validate an explicitly authorized, code-only recovery identity transition.

This validates a binding only; callers must durably record it under the run lock
and reconcile each pending effect before allowing a continuation.
"""

from __future__ import annotations

import copy
import re

from alphahebe._internal.json_file import digest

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

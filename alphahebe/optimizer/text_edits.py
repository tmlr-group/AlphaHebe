"""Check caller-declared text editing requirements without task-specific policy."""

from __future__ import annotations

import copy
import difflib
import hashlib
import math
from dataclasses import asdict, dataclass

_JUSTIFICATION_FIELDS = {
    "affected_requirements",
    "reason",
    "replacement_or_why_safe",
    "evidence_ids",
}
EDIT_JUSTIFICATIONS_SCHEMA = {
    "type": "object",
    "additionalProperties": {
        "type": "object",
        "properties": {
            **{
                key: {"type": "string", "minLength": 1}
                for key in _JUSTIFICATION_FIELDS - {"evidence_ids"}
            },
            "evidence_ids": {
                "type": "array",
                "items": {"type": "string", "minLength": 1},
                "minItems": 1,
            },
        },
        "required": sorted(_JUSTIFICATION_FIELDS),
        "additionalProperties": False,
    },
}


@dataclass(frozen=True)
class TextEditPolicy:
    """The caller identifies text files; no business names or file types are inferred.

    The rewrite fraction is a textual screening threshold, not a semantic-loss
    measurement, length floor or rejection of justified rewriting. A pure line
    deletion also requires an explanation. Changed/replaced wording below the
    threshold does not automatically mean that a requirement was removed.
    """

    text_files: tuple[str, ...] = ()
    rewrite_fraction: float = 0.3
    instructions: str = ""

    def __post_init__(self):
        if not isinstance(self.instructions, str):
            raise ValueError("edit_policy instructions must be text")
        if (
            not isinstance(self.text_files, (list, tuple))
            or any(not isinstance(path, str) or not path.strip() for path in self.text_files)
            or len(set(self.text_files)) != len(self.text_files)
        ):
            raise ValueError("text_files must be unique nonempty paths")
        object.__setattr__(self, "text_files", tuple(self.text_files))
        value = self.rewrite_fraction
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 < value <= 1
        ):
            raise ValueError("rewrite_fraction must be finite and in (0, 1]")

    @property
    def identity(self):
        return {"protocol": "caller-text-edit-policy-v1", **asdict(self)}

    def bind(self, files):
        if set(self.text_files) - set(files):
            raise ValueError("edit_policy references files outside the mutable artifact")

    def assess(self, before, after, justifications, evidence_ids):
        """Validate explanations before storage; retain exact parent/proposal hashes.

        Evidence membership proves only an authorized reference, not causality or
        semantic completeness. Neither held-out feedback nor a second model is used.
        """
        self.bind(before)
        if not isinstance(justifications, dict) or set(justifications) - set(self.text_files):
            raise ValueError("edit_justifications must name declared text files only")
        audits = {}
        missing = []
        all_after = list(after.values())
        for path in self.text_files:
            old, new = before[path], after[path]
            if old == new:
                if path in justifications:
                    raise ValueError("Edit justification names an unchanged file: " + path)
                continue
            matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
            retained = sum(block.size for block in matcher.get_matching_blocks())
            fraction = 1 - retained / max(len(old), 1)
            deleted = []
            lines_before, lines_after = old.splitlines(), new.splitlines()
            for tag, start, end, _, _ in difflib.SequenceMatcher(
                None, lines_before, lines_after, autojunk=False
            ).get_opcodes():
                if tag == "delete":
                    block = "\n".join(lines_before[start:end]).strip()
                    if block and not any(block in text for text in all_after):
                        deleted.append({"start_line": start + 1, "end_line": end, "text": block})
            required = bool(deleted) or (bool(old.strip()) and fraction >= self.rewrite_fraction)
            explanation = justifications.get(path)
            if explanation is not None:
                if not isinstance(explanation, dict) or set(explanation) != _JUSTIFICATION_FIELDS:
                    raise ValueError(
                        "Edit justification requires affected_requirements, reason, "
                        "replacement_or_why_safe and evidence_ids"
                    )
                if any(
                    not isinstance(explanation[key], str) or not explanation[key].strip()
                    for key in _JUSTIFICATION_FIELDS - {"evidence_ids"}
                ):
                    raise ValueError("Edit explanation fields must be nonempty text")
                refs = explanation["evidence_ids"]
                if (
                    not isinstance(refs, list)
                    or not refs
                    or any(not isinstance(ref, str) or ref not in evidence_ids for ref in refs)
                ):
                    raise ValueError(
                        "Edits must reference this diagnosis's authorized training evidence"
                    )
            if required and explanation is None:
                missing.append(path)
            audits[path] = {
                "before_sha256": hashlib.sha256(old.encode()).hexdigest(),
                "after_sha256": hashlib.sha256(new.encode()).hexdigest(),
                "before_characters": len(old),
                "after_characters": len(new),
                "rewritten_fraction": fraction,
                "deleted_blocks": deleted,
                "justification_required": required,
                "justification": copy.deepcopy(explanation),
                "semantic_preservation": "not_verified",
            }
        if missing:
            raise ValueError(
                "Text deletion or substantial rewriting needs edit_justifications for: "
                + ", ".join(missing)
                + ". Explain the affected requirements, training evidence and replacement/removal, "
                "following the caller's editing instructions."
            )
        return {"policy": self.identity, "files": audits, "semantic_preservation": "not_verified"}


def resolve_edit_policy(value):
    if value is None:
        return TextEditPolicy()
    if isinstance(value, TextEditPolicy):
        return value
    if not isinstance(value, dict) or set(value) - {
        "text_files",
        "rewrite_fraction",
        "instructions",
    }:
        raise ValueError("edit_policy accepts text_files, rewrite_fraction and instructions only")
    return TextEditPolicy(**value)

"""File proposal port on top of the existing bounded source materializer."""

from __future__ import annotations

import hashlib

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.source import SourceMutation


class SourceFileAdapter:
    def __init__(self, materializer, validate_candidate=None):
        self.materializer = materializer
        if validate_candidate is not None and not callable(validate_candidate):
            raise TypeError("validate_candidate must be callable")
        self._validate_candidate = validate_candidate
        if any(s.operation != "replace_file" for s in materializer.policy.allowed_selectors):
            raise ValueError("File search requires replace_file selectors")

    def files(self, candidate):
        # A full Git snapshot can contain protected tests/evaluator files. Only
        # explicitly mutable source is a proposer input, even though CAS retains
        # the complete tree for execution and reconstruction.
        return {
            selector.path: candidate.files[selector.path].decode("utf-8")
            for selector in sorted(
                self.materializer.policy.allowed_selectors, key=lambda item: item.path
            )
        }

    def candidate_digest(self, candidate):
        return hashlib.sha256(self.materializer.dump(candidate).content).hexdigest()

    def rebuild(self, parent, files):
        # A corrupt or incompatible trusted parent is not a rejected proposal.
        self.materializer.validate(parent)
        allowed = {s.path: s for s in self.materializer.policy.allowed_selectors}
        if not isinstance(files, dict) or set(files) != set(allowed):
            raise CandidateValidationError(
                "Proposal must retain the exact allowlisted source file set"
            )
        candidate = parent
        for path, text in files.items():
            if not isinstance(text, str):
                raise CandidateValidationError("Candidate files must be UTF-8 text")
            before = parent.files[path]
            try:
                encoded = text.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise CandidateValidationError("Candidate files must be UTF-8 text") from exc
            if encoded == before:
                continue
            if path not in allowed:
                raise CandidateValidationError("Proposal changed a file outside its allowlist")
            try:
                candidate = self.materializer.materialize(
                    candidate,
                    SourceMutation(
                        allowed[path],
                        hashlib.sha256(before).hexdigest(),
                        text,
                    ),
                )
            except ValueError as exc:
                # Parent/policy/preimage are trusted above; local validation of
                # the proposed source (syntax, size) can reject this mutation.
                # I/O and runtime failures deliberately escape this boundary.
                raise CandidateValidationError(str(exc)) from exc
        if self.candidate_digest(candidate) == self.candidate_digest(parent):
            raise CandidateValidationError("Proposal did not change its parent")
        if self._validate_candidate is not None:
            try:
                self._validate_candidate(candidate)
            except CandidateValidationError:
                raise
            except (ValueError, TypeError, KeyError) as exc:
                raise CandidateValidationError(str(exc)) from exc
        return candidate


def validate_prompt_text(text: str) -> str:
    """Validate the shared text-slot contract and return its effective guidance."""
    if not isinstance(text, str) or "\0" in text or len(text.encode("utf-8")) > 65536:
        raise ValueError("Prompt candidate requires at most 65536 bytes of UTF-8 text without NUL")
    return text.strip()


class PromptSourceMutation(SourceFileAdapter):
    """A text-only prompt slot, backed by the standard source allowlist and CAS."""

    def __init__(self, materializer):
        super().__init__(materializer, validate_candidate=self.read_prompt)
        selectors = materializer.policy.allowed_selectors
        if len(selectors) != 1:
            raise ValueError("Prompt mutation requires exactly one allowlisted text file")
        self.slot = next(iter(selectors))
        if not self.slot.path.endswith(".txt"):
            raise ValueError("Prompt mutation requires a .txt file")

    def describe_mutations(self):
        return {"kind": "prompt", "selector": self.slot.path, "operation": "replace_file"}

    def read_prompt(self, tree):
        raw = tree.files[self.slot.path]
        if set(tree.files) != {self.slot.path}:
            raise ValueError("Prompt candidate must be one UTF-8 text file of at most 65536 bytes")
        return validate_prompt_text(raw.decode("utf-8"))

    def apply_mutations(self, parent, edits):
        """Apply the same allowlisted text edit regardless of the target harness."""
        return super().rebuild(parent, edits)

    def rebuild(self, parent, files):
        return self.apply_mutations(parent, files)

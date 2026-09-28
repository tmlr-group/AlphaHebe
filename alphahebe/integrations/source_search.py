"""File proposal port on top of the existing bounded source materializer."""

from __future__ import annotations

import hashlib

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.source import SourceMutation


class SourceFileAdapter:
    def __init__(self, materializer):
        self.materializer = materializer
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
        return candidate

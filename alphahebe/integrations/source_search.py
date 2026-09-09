"""File proposal port on top of the existing bounded source materializer."""

from __future__ import annotations

import hashlib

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
            for selector in self.materializer.policy.allowed_selectors
        }

    def candidate_digest(self, candidate):
        return hashlib.sha256(self.materializer.dump(candidate).content).hexdigest()

    def rebuild(self, parent, files):
        allowed = {s.path: s for s in self.materializer.policy.allowed_selectors}
        if not isinstance(files, dict) or set(files) != set(allowed):
            raise ValueError("Proposal must retain the exact allowlisted source file set")
        candidate = parent
        for path, text in files.items():
            if not isinstance(text, str):
                raise TypeError("Candidate files must be UTF-8 text")
            before = parent.files[path]
            if text.encode() == before:
                continue
            if path not in allowed:
                raise PermissionError("Proposal changed a file outside its allowlist")
            candidate = self.materializer.materialize(
                candidate,
                SourceMutation(
                    allowed[path],
                    hashlib.sha256(before).hexdigest(),
                    text,
                ),
            )
        if self.candidate_digest(candidate) == self.candidate_digest(parent):
            raise ValueError("Proposal did not change its parent")
        return candidate

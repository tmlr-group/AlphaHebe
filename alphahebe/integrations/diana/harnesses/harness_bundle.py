"""Meta-Harness whole-bundle edits over the existing source CAS and Pi runtime."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.integrations.diana.runtime.native import native_harness

EDIT_SCOPE = "full_harness"


class HarnessBundleArtifactAdapter(SourceArtifactAdapter):
    """Archive all candidate files, including additions and removals, as one version."""

    def validate_candidate(self, incumbent, candidate, mutation_policy):
        if mutation_policy != self.policy:
            raise ValueError("Harness bundle mutation policy mismatch")
        self.materializer.validate(incumbent)
        self.materializer.validate(candidate)
        if candidate.revision != incumbent.revision:
            raise ValueError("Harness bundle changed its original revision")
        with tempfile.TemporaryDirectory(prefix="hebe-bundle-check-") as temporary:
            root = self.materializer.export(candidate, Path(temporary) / "candidate")
            validate = getattr(native_harness(), "validate_pi_harness_bundle", None)
            if validate is None:
                raise RuntimeError(
                    "Full harness scope requires a qualified Diana Pi bundle runtime"
                )
            validate(root, next(iter(self.policy.allowed_selectors)).path)

    def seed(self, workspace):
        tree = self.materializer.load(workspace)
        self.validate_candidate(tree, tree, self.policy)
        return self._commit(tree, None, "baseline")

    def _commit(self, tree, parent, label, **kwargs):
        if parent is not None:
            before = self.read_config(parent)
            changes = []
            for name in sorted(before.files.keys() | tree.files.keys()):
                old, new = before.files.get(name), tree.files.get(name)
                if old != new or before.modes.get(name) != tree.modes.get(name):
                    changes.append(
                        {
                            "path": name,
                            "before_digest": hashlib.sha256(old).hexdigest()
                            if old is not None
                            else None,
                            "after_digest": hashlib.sha256(new).hexdigest()
                            if new is not None
                            else None,
                        }
                    )
            kwargs["mutation_record"] = {
                **(kwargs.get("mutation_record") or {}),
                "edit_scope": EDIT_SCOPE,
                "bundle_changes": changes,
            }
        return super()._commit(tree, parent, label, **kwargs)


class HarnessBundleFileAdapter:
    edit_scope = EDIT_SCOPE

    def __init__(self, adapter):
        self.adapter = adapter

    def files(self, candidate):
        return {name: text.decode("utf-8") for name, text in candidate.files.items()}

    def candidate_digest(self, candidate):
        return self.adapter.candidate_digest(candidate)

    def rebuild(self, parent, files):
        try:
            if not isinstance(files, dict) or not files:
                raise ValueError("Harness proposal requires the complete candidate bundle")
            candidate = SourceTree(
                parent.revision,
                {name: text.encode("utf-8") for name, text in files.items()},
                {name: parent.modes.get(name, "100644") for name in files},
            )
            self.adapter.validate_candidate(parent, candidate, self.adapter.policy)
        except (ValueError, TypeError, AttributeError, UnicodeError) as error:
            raise CandidateValidationError(str(error)) from error
        if self.candidate_digest(candidate) == self.candidate_digest(parent):
            raise CandidateValidationError("Proposal did not change its parent")
        return candidate

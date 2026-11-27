"""Versioned source mutation plus AlphaDiana JSON-stdio harness execution."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe._internal.deadline import Deadline
from alphahebe.artifacts import ArtifactVersion, PromptPatch, RolePromptTarget
from alphahebe.integrations.bindings.source import (
    SourceMutation,
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.runs import RunRepository


class SourceArtifactAdapter:
    """Reuse the existing source materializer for both prompt and Workflow ports."""

    def __init__(
        self,
        repository: RunRepository,
        run_id: str,
        *,
        revision: str,
        policy: SourceMutationPolicy,
        prompt_slots: Mapping[str, SourceSelector] | None = None,
        method_id: str = "external-workflow",
    ):
        self.repository, self.run_id, self.policy = repository, run_id, policy
        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError("method_id must be non-empty")
        self.method_id = method_id
        self.materializer = SourceWorkspaceMaterializer(revision, policy)
        self.prompt_slots = dict(prompt_slots or {})
        if not set(self.prompt_slots.values()) <= policy.allowed_selectors:
            raise ValueError("Prompt slots must be allowlisted source selectors")

    def _commit(
        self,
        tree: SourceTree,
        parent: ArtifactVersion | None,
        label: str,
        *,
        method_id: str | None = None,
        parent_version_ids: tuple[str, ...] | None = None,
        mutation_record: dict | None = None,
    ):
        payload = self.materializer.dump(tree)
        parents = (
            tuple(parent_version_ids)
            if parent_version_ids is not None
            else ((parent.version_id,) if parent else ())
        )
        if parent is not None and (not parents or parents[0] != parent.version_id):
            raise ValueError("Registration must retain its primary search parent")
        if mutation_record is not None and {"kind", "changes", "digest"}.intersection(
            mutation_record
        ):
            raise ValueError("Candidate metadata cannot override artifact mutation identity")
        mutation = {"kind": "source", "changes": []}
        if parent is not None:
            before = self.read_config(parent)
            mutation["changes"] = [
                {
                    **asdict(selector),
                    "before_digest": hashlib.sha256(
                        self._text(before, selector).encode()
                    ).hexdigest(),
                    "after_digest": hashlib.sha256(self._text(tree, selector).encode()).hexdigest(),
                }
                for selector in sorted(self.policy.allowed_selectors, key=repr)
                if self._text(before, selector) != self._text(tree, selector)
            ]
        if mutation_record is not None:
            mutation.update(mutation_record)
        attempt = self.repository.record_attempt(
            run_id=self.run_id,
            method_id=(method_id or self.method_id) if parent else "baseline",
            status="proposed",
            parent_version_ids=parents,
            method_candidate_id=label,
            proposal={"digest": self.candidate_digest(tree)},
            idempotency_key=f"{label}:attempt",
        )
        return self.repository.commit_artifact(
            run_id=self.run_id,
            attempt_id=attempt.attempt_id,
            payload=payload,
            parent_version_ids=parents,
            mutation=mutation,
            idempotency_key=f"{label}:version",
        )

    def register_workflow(self, parent, candidate, candidate_id, *, parent_version_ids, mutation):
        """Publish a proposed version before evaluation, retaining all search parents."""
        self.validate_candidate(self.read_config(parent), candidate, self.policy)
        return self._commit(
            candidate,
            parent,
            candidate_id,
            parent_version_ids=parent_version_ids,
            mutation_record=mutation,
        )

    def seed(self, workspace: str | Path):
        return self._commit(self.materializer.load(workspace), None, "baseline")

    def read_config(self, version: ArtifactVersion) -> SourceTree:
        if (
            self.repository.get_version(version.version_id) != version
            or version.run_id != self.run_id
        ):
            raise ValueError("Source artifact does not belong to this run")
        return self.materializer.load(self.repository.load_payload(version.version_id))

    def candidate_digest(self, candidate: SourceTree) -> str:
        return hashlib.sha256(self.materializer.dump(candidate).content).hexdigest()

    def _text(self, tree: SourceTree, selector: SourceSelector) -> str:
        label = f"{selector.path}:{selector.symbol or selector.operation}"
        return self.materializer.project(tree)[label]

    def validate_candidate(self, incumbent, candidate, mutation_policy):
        if mutation_policy != self.policy:
            raise ValueError("Source mutation policy mismatch")
        rebuilt = incumbent
        for selector in sorted(self.policy.allowed_selectors, key=lambda value: repr(value)):
            before = self._text(rebuilt, selector)
            after = self._text(candidate, selector)
            if before != after:
                rebuilt = self.materializer.materialize(
                    rebuilt,
                    SourceMutation(
                        selector,
                        hashlib.sha256(before.encode()).hexdigest(),
                        after,
                    ),
                )
        if rebuilt != candidate:
            raise PermissionError("Source candidate changed content outside its mutation allowlist")

    def materialize_workflow(self, parent, candidate, candidate_id):
        self.validate_candidate(self.read_config(parent), candidate, self.policy)
        return self._commit(candidate, parent, candidate_id)

    def read_prompt(self, version: ArtifactVersion, target: RolePromptTarget) -> str:
        return self._text(self.read_config(version), self.prompt_slots[target.role_id])

    def materialize(self, parent: ArtifactVersion, patch: PromptPatch, candidate_id: str):
        candidate = self.materializer.materialize(
            self.read_config(parent),
            SourceMutation(
                self.prompt_slots[patch.target.role_id],
                patch.before_digest,
                patch.after_text,
            ),
        )
        self.validate_candidate(self.read_config(parent), candidate, self.policy)
        return self._commit(candidate, parent, candidate_id, method_id=patch.method_id)


class SourceDianaExecutor(DianaExecutor):
    """Materialize into a new temporary directory; never run in the original checkout."""

    def __init__(
        self,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        materializer: SourceWorkspaceMaterializer,
        argv: tuple[str, ...],
        trusted_source: bool,
    ):
        if trusted_source is not True:
            raise PermissionError(
                "Source execution requires explicit trust; local is not a sandbox"
            )
        if not argv or any(not isinstance(item, str) or not item for item in argv):
            raise ValueError("Source execution requires non-empty command arguments")
        if envelope.timeout_seconds is None:
            raise ValueError("Source execution requires a positive finite evaluation timeout")
        self.materializer, self.argv = materializer, argv
        imports = (*envelope.imports, "alphahebe.integrations.diana.harnesses.process_harness")
        super().__init__(output_root, replace(envelope, imports=imports))
        self.identity = {**self.identity, "source_argv": list(argv), "trusted_source": True}
        policy = materializer.policy
        self.identity["source_policy"] = {
            **{key: value for key, value in asdict(policy).items() if key != "allowed_selectors"},
            "allowed_selectors": [
                asdict(selector) for selector in sorted(policy.allowed_selectors, key=repr)
            ],
        }
        self.identity["source_revision"] = materializer.revision
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        tree = self.materializer.load(payload)
        with tempfile.TemporaryDirectory(prefix="alphahebe-source-") as temporary:
            workspace = self.materializer.export(tree, Path(temporary) / "candidate")
            argv = [sys.executable if item == "{python}" else item for item in self.argv]
            material = {
                "name": "alphahebe_source_process",
                "version": tree.revision,
                "config": {
                    "workspace": str(workspace),
                    "argv": argv,
                    "timeout_seconds": self.envelope.timeout_seconds,
                    "trusted_source": True,
                },
            }
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )

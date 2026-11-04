"""Bind immutable source candidates to native Podman harnesses owned by Diana."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.immutable import freeze_mapping
from alphahebe.integrations.diana.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.source import SourceWorkspaceMaterializer


class HarnessSourceDianaExecutor(DianaExecutor):
    """Load one allowlisted extension/plugin from CAS in a disposable container.

    The agent template and entrypoint belong to the evaluation binding. The
    candidate cannot replace images, dependency installation or launch commands.
    """

    def __init__(
        self,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        materializer: SourceWorkspaceMaterializer,
        agent: dict,
        entrypoint: str,
    ):
        from alphahebe.integrations.diana.native import native_harness

        native = native_harness()

        fixed = DianaAgentConfigCodec().load(agent)
        if fixed["name"] not in {"pi", "deepseek_harness"}:
            raise ValueError("Source harness must be pi or deepseek_harness")
        if {"candidate_root", "candidate_entry", "candidate_digest", "_execution_id"}.intersection(
            fixed["config"]
        ):
            raise ValueError("Source binding owns candidate paths and execution identifiers")
        native.validate_config(fixed["config"], harness=fixed["name"])
        self.entrypoint = native.relative_file(entrypoint)
        if not self.entrypoint.endswith((".ts", ".js", ".mjs")):
            raise ValueError("Harness candidate entry must be a TypeScript/JavaScript module")
        for selector in materializer.policy.allowed_selectors:
            if (
                selector.operation != "replace_file"
                or not selector.path.endswith((".ts", ".js", ".mjs"))
                or "node_modules" in Path(selector.path).parts
            ):
                raise ValueError(
                    "Native candidates may only replace allowlisted JS/TS source files"
                )
        self.materializer = materializer
        self.agent = freeze_mapping(fixed)
        super().__init__(output_root, envelope)
        policy = materializer.policy
        self.identity.update(
            source_executor="native_harness",
            source_revision=materializer.revision,
            source_policy={
                **{
                    key: value
                    for key, value in asdict(policy).items()
                    if key != "allowed_selectors"
                },
                "allowed_selectors": [
                    asdict(selector) for selector in sorted(policy.allowed_selectors, key=repr)
                ],
            },
            source_agent=self.agent,
            source_entrypoint=self.entrypoint,
        )
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        from alphahebe.integrations.diana.native import native_harness

        native = native_harness()

        tree = self.materializer.load(payload)
        if self.entrypoint not in tree.files:
            raise ValueError("Candidate entrypoint is missing from the source artifact")
        with tempfile.TemporaryDirectory(prefix="alphahebe-native-") as directory:
            # Container uid can traverse the read-only bind source.
            Path(directory).chmod(0o755)
            workspace = self.materializer.export(tree, Path(directory) / "candidate")
            workspace.chmod(0o755)
            for path in workspace.rglob("*"):
                executable = (
                    not path.is_dir()
                    and tree.modes[path.relative_to(workspace).as_posix()] == "100755"
                )
                path.chmod(0o755 if path.is_dir() or executable else 0o644)
            material = json.loads(canonical_bytes(self.agent))
            material["config"].update(
                candidate_root=str(workspace),
                candidate_entry=self.entrypoint,
                candidate_digest=native.tree_digest(workspace),
            )
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )

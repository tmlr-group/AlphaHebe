"""Submit a candidate program to a Diana-owned source-code benchmark.

This harness only returns source; the benchmark scorer owns execution and
measurement. It neither invokes a model nor invents a benchmark reward.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry

from alphahebe._internal.deadline import Deadline
from alphahebe.integrations.bindings.source import SourceSelector, SourceWorkspaceMaterializer
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
)
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope


class SourceSubmissionAgent(Agent):
    """A fixed transport for programs produced by a separate optimizer Agent."""

    name = "hebe_source_submission"

    def setup(self, config: dict) -> None:
        if set(config) - {"source", "source_sha256", "container_owner"} or not {
            "source",
            "source_sha256",
        } <= set(config):
            raise ValueError(
                "Source submission requires source, source_sha256 and optional container_owner"
            )
        self.container_owner = config.get("container_owner")
        if self.container_owner is not None and not re.fullmatch(
            r"hebe-eval-[0-9a-f]{32}", self.container_owner
        ):
            raise ValueError("Invalid controlled container owner")
        source = config["source"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Source submission must contain non-empty UTF-8 source")
        if "```" in source:
            raise ValueError(
                "Source contains Markdown fences that the benchmark parser would alter"
            )
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != config["source_sha256"]:
            raise ValueError("Source submission digest does not match its program")
        self.source = source

    def solve(self, task, sandbox=None) -> AgentResponse:
        if sandbox is not None:
            raise ValueError("Source execution isolation belongs to the benchmark scorer")
        if task.ground_truth is not None:
            raise ValueError("Source submission must receive a public task projection")
        return AgentResponse(
            answer=self.source,
            raw_output=f"```\n{self.source}\n```",
            finish_reason="stop",
            metadata={"container_owner": self.container_owner} if self.container_owner else {},
        )


AgentRegistry.register(SourceSubmissionAgent.name, SourceSubmissionAgent)


class SourceSubmissionDianaExecutor(DianaExecutor):
    """Evaluate retained solver source using an evaluator-owned Diana benchmark.

    A fresh worker and stripped environment are not an OS sandbox. The caller
    must explicitly trust local program execution or isolate the worker host.
    """

    def __init__(
        self,
        output_root: str | Path,
        envelope: EvaluationEnvelope,
        *,
        materializer: SourceWorkspaceMaterializer,
        source_file: str,
        trusted_source: bool,
    ) -> None:
        scorer_name = envelope.configuration["scorer_name"]
        self.container_mode = scorer_name == "circle_packing_container"
        self.official_ale_mode = (
            scorer_name == "ale_bench" and envelope.configuration["benchmark_name"] == "ale_bench"
        )
        concurrency = envelope.configuration.get("max_concurrent", 1)
        if (self.container_mode or self.official_ale_mode) and (
            type(concurrency) is not int or concurrency != 1
        ):
            # Samples share an evaluation-owned cleanup label. Until cleanup
            # is scoped per sample, overlapping containers are unsupported.
            raise ValueError("Container source evaluation requires max_concurrent=1")
        if trusted_source is not True and not (self.container_mode or self.official_ale_mode):
            raise PermissionError(
                "Benchmark source execution requires explicit trust; local is not a sandbox"
            )
        selector = SourceSelector(source_file, "replace_file")
        if materializer.policy.allowed_selectors != frozenset({selector}):
            raise ValueError("Source submission requires exactly one replace_file selector")
        if envelope.credential_env or envelope.scorer_credential_env:
            raise ValueError("Local source benchmarks may not receive model credentials")
        self.materializer, self.source_file = materializer, source_file
        imports = tuple(dict.fromkeys((*envelope.imports, __name__)))
        super().__init__(output_root, replace(envelope, imports=imports))
        policy = materializer.policy
        self.identity = {
            **self.identity,
            "source_executor": "benchmark_submission",
            "source_revision": materializer.revision,
            "source_entrypoint": source_file,
            "trusted_source": trusted_source,
            "execution_isolation": (
                "candidate-container"
                if self.container_mode
                else "official-ale-docker"
                if self.official_ale_mode
                else "trusted-host-process"
            ),
            "container_cleanup": "per-execution-owned-label" if self.container_mode else None,
            "source_policy": {
                **{
                    key: value
                    for key, value in asdict(policy).items()
                    if key != "allowed_selectors"
                },
                "allowed_selectors": [asdict(selector)],
            },
        }
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        tree = self.materializer.load(payload)
        if set(tree.files) != {self.source_file}:
            raise ValueError("Source submission must contain only its sole mutable program")
        source = tree.files[self.source_file].decode("utf-8")
        material = {
            "name": SourceSubmissionAgent.name,
            "version": tree.revision,
            "config": {
                "source": source,
                "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            },
        }
        runner = None
        owner = None
        if self.container_mode:
            runner = DockerPythonRunner(
                ContainerProgramConfig(**self.envelope.configuration["scorer_config"]["container"])
            )
            owner = "hebe-eval-" + uuid.uuid4().hex
            material["config"]["container_owner"] = owner
        try:
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )
        finally:
            # The outer worker deadline can SIGKILL the scorer before its own
            # finally executes. The controller process still owns this cleanup.
            if runner is not None:
                runner.cleanup_owner(owner)

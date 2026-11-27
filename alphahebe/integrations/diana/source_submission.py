"""Submit a candidate program to a Diana-owned source-code benchmark.

This harness only returns source; the benchmark scorer owns execution and
measurement. It neither invokes a model nor invents a benchmark reward.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import asdict, replace
from pathlib import Path

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry

from alphahebe._internal.deadline import Deadline
from alphahebe.integrations.diana.artifacts import canonical_bytes
from alphahebe.integrations.diana.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
)
from alphahebe.integrations.diana.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.search_feedback import TrainingFeedback
from alphahebe.integrations.source import SourceSelector, SourceWorkspaceMaterializer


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


class EvoXTrainingFeedback(TrainingFeedback):
    """Project training metrics and candidate verdicts, not evaluator internals.

    This adapter deliberately does not expose arbitrary scorer metadata,
    evaluator paths, ground truth, credentials, or protected promotion results.
    """

    def __init__(self, collector, executor, *, metric_keys=("combined_score", "validity")):
        super().__init__(collector, executor)
        if executor.envelope.configuration["scorer_name"] not in {
            "evox_problems",
            "circle_packing_container",
            "evox_native",
        }:
            raise ValueError("EvoX training projection requires its declared scorer")
        if (
            not isinstance(metric_keys, tuple)
            or any(not isinstance(key, str) or not key for key in metric_keys)
            or len(set(metric_keys)) != len(metric_keys)
        ):
            raise ValueError("metric_keys must be a tuple of unique non-empty strings")
        self.metric_keys = metric_keys

    @property
    def identity(self):
        return {
            "schema": "alphahebe.evox-training-feedback.v3",
            "authority": "search",
            "record_fields": [
                "task_id",
                "sample_index",
                "problem",
                "predicted",
                "score",
                "correct",
            ],
            "scorer_metric_keys": list(self.metric_keys),
            "candidate_error": "authorized_training_verdict",
            "candidate_error_truncated": "explicit_verdict_excerpt_indicator",
            "packing_geometry": "circle_packing_only_finite_centers_26x2_radii_26",
            "ground_truth": "excluded",
            "private_scorer_rationale": "excluded",
        }

    def __call__(self, feedback):
        projected = super().__call__(feedback)
        evidence = self.collector.evidence[feedback.candidate_id]
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((self.executor.root / reference[8:] / "result.json").read_text())
        examples = []
        evidence_ids = []
        for row in result["records"]:
            evidence_id = f"{reference}/{row['task_id']}/{row.get('sample_index', 0)}"
            evidence_ids.append(evidence_id)
            metadata = row.get("score_metadata", {})
            metrics = {
                key: value
                for key, value in metadata.get("metrics", {}).items()
                if key in self.metric_keys
            }
            if any(
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                for value in metrics.values()
            ):
                raise ValueError("Projected EvoX metrics must be finite numbers")
            candidate_error = metadata.get("candidate_error")
            if candidate_error is not None and not isinstance(candidate_error, str):
                raise ValueError("Candidate verdict must be text or absent")
            packing_geometry = metadata.get("packing_geometry")
            if packing_geometry is not None:
                from alphadiana.benchmarks.circle_packing_container import validated_arrays

                if (
                    self.executor.envelope.configuration["scorer_name"]
                    != "circle_packing_container"
                    or not isinstance(packing_geometry, dict)
                    or set(packing_geometry) != {"centers", "radii"}
                ):
                    raise ValueError("Packing evidence must contain only declared numeric arrays")
                centers, radii = validated_arrays(
                    [packing_geometry["centers"], packing_geometry["radii"], None]
                )
                packing_geometry = {"centers": centers.tolist(), "radii": radii.tolist()}
            examples.append(
                {
                    "evidence_id": evidence_id,
                    "task_id": row["task_id"],
                    "input": row["problem"],
                    "output": row["predicted"],
                    "score": row["score"],
                    "correct": row["correct"],
                    "metrics": metrics,
                    "candidate_error": candidate_error,
                    "candidate_error_truncated": metadata.get("candidate_error_truncated", False),
                    "packing_geometry": packing_geometry,
                }
            )
        return {
            "per_task": projected["per_task"],
            "examples": examples,
            "evidence_ids": evidence_ids,
        }

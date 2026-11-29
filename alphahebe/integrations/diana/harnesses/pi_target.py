"""Diana executes an immutable-model Pi agent with a mutable declarative harness.

The candidate is the harness, not the program produced by that harness. Only
trusted Python interprets its configuration; generated source is passed onward
to a candidate-only sandbox and is never imported into the trusted verifier.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
import uuid
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec, canonical_bytes
from alphahebe.integrations.diana.runtime.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
)
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.integrations.pi.target import (
    MAX_ANSWER_BYTES,
    MAX_HARNESS_BYTES,
    MAX_INPUT_BYTES,
    TargetPiRunner,
    validate_target_harness,
)

_AGENT_NAME = "hebe_pi_target"
_TRACE_SCHEMA = "alphahebe.pi-target-trace.v1"
_PRIVATE_KEY_ENV = "HEBE_TARGET_PI_API_KEY"


def _public_problem(row, envelope):
    """Reconstruct the provider's public projection for retained-input verification."""
    if envelope.configuration["benchmark_name"] != "evox_native":
        return row["problem"]
    from alphadiana.benchmarks.base import BenchmarkTask
    from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark

    task = BenchmarkTask(
        task_id=row["task_id"],
        problem=row["problem"],
        ground_truth=None,
        metadata={
            "native_task": json.loads(
                canonical_bytes(envelope.configuration["benchmark_config"]["task"])
            )
        },
    )
    return EvoXNativeBenchmark().public_task(task).problem


def _config_record(config):
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(config).items()
    }


def _load_config(value):
    options = dict(value)
    for key in ("sdk_path", "codex_auth_file"):
        if options.get(key) is not None:
            options[key] = Path(options[key])
    config = PiOptimizerConfig(**options)
    if config.isolate_process_group is not False:
        raise ValueError("Target Pi must inherit the enclosing Diana worker process group")
    if config.codex_auth_file is not None and not config.codex_auth_file.is_absolute():
        raise ValueError("Target Codex auth file must be an explicit absolute path")
    return config


def validate_target_artifact(payload):
    material = DianaAgentConfigCodec().load(payload)
    if (
        material["name"] != _AGENT_NAME
        or material["version"] != "1"
        or set(material["config"]) != {"harness"}
    ):
        raise ValueError("Target artifact must contain only hebe_pi_target v1 config.harness")
    material["config"]["harness"] = validate_target_harness(material["config"]["harness"])
    return material


def _project_trace(trace):
    """Validate a narrow, bounded trace; reject rather than silently truncate."""
    if not isinstance(trace, dict) or set(trace) != {
        "schema",
        "artifact_sha256",
        "harness_sha256",
        "answer_sha256",
        "generated_source",
        "stages",
    }:
        raise ValueError("Target trace does not match its declared schema")
    if trace["schema"] != _TRACE_SCHEMA:
        raise ValueError("Unsupported target trace schema")
    answer = trace["generated_source"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Target trace requires its actual generated source")
    if hashlib.sha256(answer.encode()).hexdigest() != trace["answer_sha256"]:
        raise ValueError("Generated source differs from its target trace digest")
    if any(
        not isinstance(trace[key], str) or not re.fullmatch(r"[a-f0-9]{64}", trace[key])
        for key in ("harness_sha256", "artifact_sha256")
    ):
        raise ValueError("Target trace requires the executed harness digest")
    stages = trace["stages"]
    if not isinstance(stages, list) or not 1 <= len(stages) <= 3:
        raise ValueError("Target trace requires one to three executed stages")
    for index, stage in enumerate(stages):
        if not isinstance(stage, dict) or set(stage) != {
            "index",
            "system_prompt",
            "rendered_input",
            "output",
            "model_identity",
        }:
            raise ValueError("Unexpected target stage evidence fields")
        if type(stage["index"]) is not int or stage["index"] != index:
            raise ValueError("Target stage evidence order changed")
        if any(
            not isinstance(stage[key], str) for key in ("system_prompt", "rendered_input", "output")
        ):
            raise ValueError("Target stage evidence must contain actual text inputs and outputs")
        limits = {
            "system_prompt": MAX_HARNESS_BYTES + 4096,
            "rendered_input": MAX_INPUT_BYTES,
            "output": MAX_ANSWER_BYTES,
        }
        if any(len(stage[key].encode()) > limit for key, limit in limits.items()):
            raise ValueError("Target stage evidence exceeds its fixed text bound")
        model = stage["model_identity"]
        if not isinstance(model, dict) or set(model) != {
            "provider",
            "model",
            "thinking_level",
            "version",
            "tools",
            "skills",
        }:
            raise ValueError("Target model evidence must contain only declared identity fields")
        if any(
            not isinstance(model[key], str) or not model[key]
            for key in ("provider", "model", "thinking_level", "version")
        ):
            raise ValueError("Target model evidence fields must be nonempty text")
        if model["skills"] != [] or model["tools"] != (
            ["submit_answer"] if index == len(stages) - 1 else []
        ):
            raise ValueError("Target evidence contains unexpected tools or optimizer Skills")
    if len(answer.encode()) > MAX_ANSWER_BYTES:
        raise ValueError("Target answer evidence exceeds its fixed text bound")
    return json.loads(canonical_bytes(trace))


class PiTargetAgent(Agent):
    """A separate target Pi session; optimizer conversations and Skills never enter."""

    name = _AGENT_NAME
    version = "1"

    def setup(self, config):
        required = {
            "harness",
            "target",
            "target_identity",
            "container_owner",
            "execution_context",
            "target_event_log",
        }
        if set(config) - (required | {"api_key"}) or not required <= set(config):
            raise ValueError("Unexpected target Pi execution configuration")
        self.harness = validate_target_harness(config["harness"])
        self.target = _load_config(config["target"])
        self.owner = config["container_owner"]
        if not isinstance(self.owner, str) or not re.fullmatch(
            r"hebe-eval-[a-f0-9]{32}", self.owner
        ):
            raise ValueError("Invalid controlled target container owner")
        if canonical_bytes(PiOptimizerSession(self.target).identity) != canonical_bytes(
            config["target_identity"]
        ):
            raise ValueError("Target Pi runtime identity changed")
        self.api_key = config.get("api_key")
        if self.target.api_key_env:
            if not isinstance(self.api_key, str) or not self.api_key:
                raise ValueError("Target API key must be injected by the evaluator")
        elif self.api_key is not None:
            raise ValueError("Codex target may not receive an unrelated API key")
        self.execution_context = config["execution_context"]
        if not isinstance(self.execution_context, str) or not self.execution_context:
            raise ValueError("Target requires its fixed public execution contract")
        self.event_path = Path(config["target_event_log"])
        if (
            not self.event_path.is_absolute()
            or self.event_path.is_symlink()
            or not self.event_path.is_file()
            or self.event_path.name != self.owner + ".jsonl"
        ):
            raise ValueError("Target event log must be the controller-reserved private file")

    def solve(self, task, sandbox=None):
        if (
            task.ground_truth is not None
            or task.metadata
            or task.attachments
            or sandbox is not None
        ):
            raise ValueError(
                "Target Pi requires only a public text task without evaluator metadata"
            )
        started = time.monotonic()
        target = self.target
        previous_key = os.environ.get(_PRIVATE_KEY_ENV)
        if self.api_key is not None:
            target = replace(target, api_key_env=_PRIVATE_KEY_ENV)
        call_id = uuid.uuid4().hex
        with self.event_path.open("a", encoding="utf-8") as events:

            def record(event):
                events.write(
                    canonical_bytes({"target_call_id": call_id, "event": event}).decode() + "\n"
                )
                events.flush()
                os.fsync(events.fileno())

            try:
                if self.api_key is not None:
                    os.environ[_PRIVATE_KEY_ENV] = self.api_key
                record(
                    {
                        "type": "target_call_started",
                        "task_id": task.task_id,
                        "harness_sha256": digest(self.harness),
                    }
                )
                result = TargetPiRunner(PiOptimizerSession(target)).run(
                    task.problem + "\n\n" + self.execution_context,
                    self.harness,
                    on_event=record,
                )
                record(
                    {
                        "type": "target_call_complete",
                        "answer_sha256": result.answer_sha256,
                        "generated_source": result.answer,
                    }
                )
            except BaseException as exc:
                record({"type": "target_call_failed", "error_type": type(exc).__name__})
                raise
            finally:
                if self.api_key is not None:
                    if previous_key is None:
                        os.environ.pop(_PRIVATE_KEY_ENV, None)
                    else:
                        os.environ[_PRIVATE_KEY_ENV] = previous_key
        trace = _project_trace(
            {
                "schema": _TRACE_SCHEMA,
                "artifact_sha256": digest(
                    {"name": _AGENT_NAME, "version": "1", "config": {"harness": self.harness}}
                ),
                "harness_sha256": result.harness_sha256,
                "answer_sha256": result.answer_sha256,
                "generated_source": result.answer,
                "stages": [
                    {
                        **{
                            key: stage[key]
                            for key in ("index", "system_prompt", "rendered_input", "output")
                        },
                        "model_identity": {
                            key: stage["session_identity"][key]
                            for key in (
                                "provider",
                                "model",
                                "thinking_level",
                                "version",
                                "tools",
                                "skills",
                            )
                        },
                    }
                    for stage in result.stages
                ],
            }
        )
        if trace["harness_sha256"] != digest(self.harness):
            raise ValueError("Target ran a different declarative harness")
        usage = result.usage
        return AgentResponse(
            answer=result.answer,
            raw_output=result.answer,
            trajectory=[
                message
                for stage in trace["stages"]
                for message in (
                    {"role": "user", "content": stage["rendered_input"]},
                    {"role": "assistant", "content": stage["output"]},
                )
            ],
            token_usage={
                "prompt_tokens": usage.get("input", 0)
                + usage.get("cacheRead", 0)
                + usage.get("cacheWrite", 0),
                "completion_tokens": usage.get("output", 0),
            },
            wall_time_sec=time.monotonic() - started,
            metadata={
                "container_owner": self.owner,
                "target_trace": trace,
                "target_usage": result.usage,
                "target_event_log": str(self.event_path),
                "target_call_id": call_id,
                "target_events": [
                    {key: stage[key] for key in ("index", "session_identity", "events", "usage")}
                    for stage in result.stages
                ],
            },
            finish_reason="stop",
        )


AgentRegistry.register(_AGENT_NAME, PiTargetAgent)


class PiTargetDianaExecutor(DianaExecutor):
    """Bind target model/auth/runtime outside the mutable harness artifact."""

    def __init__(
        self,
        output_root,
        envelope: EvaluationEnvelope,
        *,
        target: PiOptimizerConfig,
        execution_context: str,
    ):
        if (
            not isinstance(execution_context, str)
            or not execution_context.strip()
            or len(execution_context.encode()) > 64 * 1024
        ):
            raise ValueError("Execution context must be explicit nonempty text of at most 64 KiB")
        concurrency = envelope.configuration.get("max_concurrent", 1)
        if type(concurrency) is not int or concurrency != 1:
            raise ValueError("Target Pi evaluation requires max_concurrent=1")
        scorer_name = envelope.configuration["scorer_name"]
        if scorer_name not in {"circle_packing_container", "evox_native"}:
            raise ValueError("Target Pi source evaluation requires a candidate-only sandbox scorer")
        if envelope.public_metadata_keys or envelope.scorer_credential_env:
            raise ValueError("Target Pi may not receive evaluator metadata or scorer credentials")
        node = shutil.which(target.node) or target.node
        if "/" in node:
            node = str(Path(node).resolve())
        self.target = _load_config(
            _config_record(
                replace(
                    target,
                    isolate_process_group=False,
                    node=node,
                    sdk_path=Path(target.sdk_path).resolve()
                    if target.sdk_path is not None
                    else None,
                )
            )
        )
        self.container = None
        if scorer_name == "circle_packing_container":
            self.container = ContainerProgramConfig(
                **envelope.configuration["scorer_config"]["container"]
            )
            candidate_timeout = self.container.timeout_seconds
        else:
            from alphadiana.benchmarks.skydiscover.catalog import validate_native_task
            from alphadiana.harness.native_program import (
                NativeProgramConfig,
                NativePythonRunner,
            )

            if envelope.configuration["benchmark_name"] != "evox_native":
                raise ValueError("Native sandbox scoring requires its validated benchmark")
            if set(envelope.configuration["scorer_config"]) != {"native", "runtime_identity"}:
                raise ValueError("Native scorer requires exactly native and runtime_identity")
            benchmark = envelope.configuration["benchmark_config"]
            if set(benchmark) != {"task", "authority"}:
                raise ValueError("Native benchmark requires exactly task and authority")
            validate_native_task(benchmark["task"], benchmark["authority"])
            native = NativeProgramConfig(**envelope.configuration["scorer_config"]["native"])
            with closing(NativePythonRunner(native)) as candidate_runtime:
                actual_runtime = candidate_runtime.preflight()
            if canonical_bytes(actual_runtime) != canonical_bytes(
                envelope.configuration["scorer_config"]["runtime_identity"]
            ):
                raise ValueError("Native candidate runtime changed before target dispatch")
            candidate_timeout = native.timeout_seconds
        if (
            envelope.timeout_seconds is not None
            and envelope.timeout_seconds <= 3 * target.timeout_seconds + candidate_timeout + 30
        ):
            raise ValueError(
                "Evaluation timeout must cover three target sessions "
                "plus candidate execution and cleanup"
            )
        credentials = {"api_key": target.api_key_env} if target.api_key_env else {}
        if envelope.credential_env and dict(envelope.credential_env) != credentials:
            raise ValueError("Target credentials differ from the fixed model binding")
        imports = tuple(dict.fromkeys((*envelope.imports, __name__)))
        self.execution_context = execution_context
        super().__init__(
            output_root, replace(envelope, imports=imports, credential_env=credentials)
        )
        self.target_identity = PiOptimizerSession(self.target).identity
        self.identity.update(
            target_executor="pi_target_harness",
            target_session=self.target_identity,
            target_auth={
                "mode": "codex-readonly-file" if target.codex_auth_file else "api-key-env",
                "env_name": target.api_key_env,
                "file_path_digest": digest(str(target.codex_auth_file))
                if target.codex_auth_file
                else None,
            },
            target_runtime_paths={
                "node": self.target.node,
                "sdk_path": str(self.target.sdk_path) if self.target.sdk_path else None,
            },
            execution_isolation=(
                "trusted-declarative-pi-and-candidate-container"
                if self.container is not None
                else "trusted-declarative-pi-and-candidate-seatbelt-rpc"
            ),
            target_timeout="fixed-per-session-max-three-stages",
            execution_context=self.execution_context,
            container_cleanup="per-execution-owned-label" if self.container is not None else None,
            native_cleanup="controller-owned-pid-created-plus-worker-process-group"
            if self.container is None
            else None,
        )
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        material = validate_target_artifact(payload)
        owner = "hebe-eval-" + uuid.uuid4().hex
        event_directory = self.root / "target-events"
        event_directory.mkdir(mode=0o700, exist_ok=True)
        event_path = event_directory / (owner + ".jsonl")
        with event_path.open("x") as events:
            event_path.chmod(0o600)
            events.write(
                canonical_bytes(
                    {
                        "event": {
                            "type": "target_execution_reserved",
                            "candidate_id": candidate_id,
                            "artifact_sha256": hashlib.sha256(payload.content).hexdigest(),
                            "container_owner": owner,
                        }
                    }
                ).decode()
                + "\n"
            )
            events.flush()
            os.fsync(events.fileno())
        material["config"].update(
            target=_config_record(self.target),
            target_identity=self.target_identity,
            container_owner=owner,
            execution_context=self.execution_context,
            target_event_log=str(event_path),
        )
        runner = DockerPythonRunner(self.container) if self.container is not None else None
        try:
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )
        finally:
            if runner is not None:
                runner.cleanup_owner(owner)


class PiTargetTrainingFeedback(ScoredTrainingFeedback):
    """Search-only target input/behavior evidence, never arbitrary metadata."""

    @property
    def identity(self):
        return {
            **super().identity,
            "schema": "alphahebe.pi-target-training-feedback.v2",
            "target_trace": _TRACE_SCHEMA,
            "output": "verified-target-generated-source-not-scorer-placeholder",
        }

    def __call__(self, feedback):
        projected = super().__call__(feedback)
        evidence = self.collector.evidence[feedback.candidate_id]
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((self.executor.root / reference[8:] / "result.json").read_text())
        repository = self.collector.repository
        execution = repository.get_execution(self.collector.execution_id_for(feedback.candidate_id))
        payload = repository.load_payload(execution.artifact_version_id)
        if hashlib.sha256(payload.content).hexdigest() != feedback.artifact_digest:
            raise ValueError("Training trace CAS artifact differs from its execution evidence")
        harness = validate_target_artifact(payload)["config"]["harness"]
        rows = result["records"]
        for example, row in zip(projected["examples"], rows, strict=True):
            trace = _project_trace(row.get("metadata", {}).get("target_trace"))
            if trace["artifact_sha256"] != feedback.artifact_digest:
                raise ValueError("Target trace belongs to a different harness artifact")
            if trace["harness_sha256"] != digest(harness) or len(trace["stages"]) != len(
                harness["stages"]
            ):
                raise ValueError("Target trace harness differs from its retained CAS artifact")
            previous_outputs = []
            for index, stage in enumerate(trace["stages"]):
                rendered = json.loads(stage["rendered_input"])
                if (
                    not isinstance(rendered, dict)
                    or set(rendered)
                    != {
                        "problem",
                        "stage_index",
                        "stage_count",
                        "stage_instructions",
                        "previous_stage_outputs",
                    }
                    or rendered.get("problem")
                    != _public_problem(row, self.executor.envelope)
                    + "\n\n"
                    + self.executor.execution_context
                    or rendered.get("stage_index") != index
                    or rendered.get("stage_count") != len(harness["stages"])
                    or rendered.get("stage_instructions") != harness["stages"][index]
                    or rendered.get("previous_stage_outputs") != previous_outputs
                    or not stage["system_prompt"].endswith(harness["system_prompt"])
                    or any(
                        stage["model_identity"][key] != self.executor.target_identity[key]
                        for key in ("provider", "model", "thinking_level", "version")
                    )
                ):
                    raise ValueError("Target rendered inputs differ from its retained harness")
                previous_outputs.append(stage["output"])
            if row.get("score_metadata", {}).get("source_sha256") != trace["answer_sha256"]:
                raise ValueError("Scored program differs from actual target-generated source")
            example["output"] = trace["generated_source"]
            example["target_trace"] = trace
        return projected

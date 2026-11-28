"""Diana executes CAS-backed Pi harness modules through a native source sandbox.

The mutable artifact is JavaScript, not the generated Python solver. Source
execution, model authorization and trace receipts belong to the trusted runner;
the original benchmark scorer retains sole authority over the solver's score.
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

from alphadiana.benchmarks.skydiscover.catalog import validate_native_task
from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.native_program import NativeProgramConfig, NativePythonRunner
from alphadiana.harness.registry import AgentRegistry

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.source import SourceWorkspaceMaterializer
from alphahebe.integrations.diana.harnesses.pi_target import (
    _config_record,
    _load_config,
    _public_problem,
)
from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.pi.source_target import PiSourceTargetConfig, PiSourceTargetRunner

_AGENT_NAME = "hebe_pi_source_target"
_TRACE_SCHEMA = "alphahebe.pi-source-execution-trace.v1"
_BROKER_TRACE_SCHEMA = "alphahebe.pi-source-target-trace.v1"
_PRIVATE_KEY_ENV = "HEBE_SOURCE_PI_API_KEY"
_SHA256 = re.compile(r"[a-f0-9]{64}")


def _file_digests(files):
    return {path: hashlib.sha256(content).hexdigest() for path, content in sorted(files.items())}


def _hash(value, label):
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"Source trace requires a lowercase sha256 for {label}")
    return value


def _project_trace(trace, *, target, harness):
    """Verify trusted broker receipts without accepting candidate-authored claims."""
    trace = json.loads(canonical_bytes(trace))
    if not isinstance(trace, dict) or set(trace) != {
        "schema",
        "artifact_sha256",
        "source_sha256",
        "source_files",
        "answer_sha256",
        "generated_source",
        "public_input",
        "runtime_identity",
        "broker_trace",
        "usage",
    }:
        raise ValueError("Source target trace does not match its declared schema")
    if trace["schema"] != _TRACE_SCHEMA:
        raise ValueError("Unsupported source target trace schema")
    for key in ("artifact_sha256", "source_sha256", "answer_sha256"):
        _hash(trace[key], key)
    files = trace["source_files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("Source target trace requires its loaded file digests")
    for path, checksum in files.items():
        if not isinstance(path, str):
            raise ValueError("Source target trace paths must be text")
        _hash(checksum, path)
    if digest(files) != trace["source_sha256"]:
        raise ValueError("Source target trace file digests differ from loaded source")
    answer = trace["generated_source"]
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or len(answer.encode()) > harness.answer_bytes
        or hashlib.sha256(answer.encode()).hexdigest() != trace["answer_sha256"]
    ):
        raise ValueError("Source target trace differs from its generated Python answer")
    if not isinstance(trace["public_input"], dict) or set(trace["public_input"]) != {"problem"}:
        raise ValueError("Source target receives only its explicit public problem")
    broker = trace["broker_trace"]
    if not isinstance(broker, dict) or set(broker) != {
        "schema",
        "source_sha256",
        "answer_sha256",
        "requests",
        "submitted",
    }:
        raise ValueError("Unexpected source model broker trace")
    if (
        broker["schema"] != _BROKER_TRACE_SCHEMA
        or broker["source_sha256"] != trace["source_sha256"]
        or broker["answer_sha256"] != trace["answer_sha256"]
    ):
        raise ValueError("Source model broker trace identity differs from execution")
    requests = broker["requests"]
    if not isinstance(requests, list) or not 1 <= len(requests) <= harness.max_model_calls:
        raise ValueError("Source target requires bounded actual model invocations")
    ids = []
    observed = {name: 0 for name in ("input", "output", "cacheRead", "cacheWrite", "tool_calls")}
    for request in requests:
        if not isinstance(request, dict) or set(request) != {
            "id",
            "provider",
            "model",
            "thinking_level",
            "request_sha256",
            "response_sha256",
            "context",
            "response",
        }:
            raise ValueError("Unexpected source broker request fields")
        if any(
            request[key] != getattr(target, key) for key in ("provider", "model", "thinking_level")
        ):
            raise ValueError("Source model broker ran a different target policy")
        if not isinstance(request["id"], str) or not request["id"]:
            raise ValueError("Source broker request requires an identity")
        ids.append(request["id"])
        _hash(request["request_sha256"], "request")
        _hash(request["response_sha256"], "response")
        if not isinstance(request["context"], dict) or not isinstance(request["response"], dict):
            raise ValueError("Source broker model input/output must be JSON mappings")
        response = request["response"]
        if (
            digest(request["context"]) != request["request_sha256"]
            or digest(response) != request["response_sha256"]
        ):
            raise ValueError("Source broker input/output differs from its receipt digests")
        if any(response.get(key) != getattr(target, key) for key in ("provider", "model")):
            raise ValueError("Source broker response came from a different model")
        content = response.get("content")
        provider_usage = response.get("usage")
        if (
            not isinstance(content, list)
            or any(not isinstance(item, dict) for item in content)
            or not isinstance(provider_usage, dict)
        ):
            raise ValueError("Source broker response has no actual content/usage records")
        observed["tool_calls"] += sum(item.get("type") == "toolCall" for item in content)
        for key in ("input", "output", "cacheRead", "cacheWrite"):
            value = provider_usage.get(key, 0)
            if type(value) is not int or value < 0:
                raise ValueError("Source broker provider usage must contain valid counters")
            observed[key] += value
    if len(set(ids)) != len(ids):
        raise ValueError("Source broker request identities must be unique")
    submitted = broker["submitted"]
    if not isinstance(submitted, dict) or set(submitted) != {
        "answer_sha256",
        "model_calls",
        "tool_calls",
    }:
        raise ValueError("Source broker must retain the actual submission receipt")
    if (
        submitted["answer_sha256"] != trace["answer_sha256"]
        or type(submitted["model_calls"]) is not int
        or submitted["model_calls"] != len(requests)
    ):
        raise ValueError("Source submission does not match actual broker calls")
    usage = trace["usage"]
    if not isinstance(usage, dict) or set(usage) != {
        "input",
        "output",
        "cacheRead",
        "cacheWrite",
        "total",
        "model_calls",
        "tool_calls",
        "reported_cost",
        "cost_basis",
    }:
        raise ValueError("Source target usage must contain only declared broker counters")
    # The current broker has no configured monetary pricing. SDK zero-valued
    # price metadata is not an observed zero-dollar provider charge.
    if usage["reported_cost"] is not None or usage["cost_basis"] != "unconfigured":
        raise ValueError("Source target monetary cost is unconfigured, not a measured price")
    for name in (
        "input",
        "output",
        "cacheRead",
        "cacheWrite",
        "total",
        "model_calls",
        "tool_calls",
    ):
        value = usage.get(name)
        if type(value) is not int or value < 0:
            raise ValueError("Source target usage requires actual nonnegative integer counters")
    if (
        usage["model_calls"] != len(requests)
        or type(submitted["tool_calls"]) is not int
        or submitted["tool_calls"] != usage["tool_calls"]
        or usage["tool_calls"] > harness.max_tool_calls
    ):
        raise ValueError("Source target usage differs from bounded broker receipts")
    observed["model_calls"] = len(requests)
    observed["total"] = sum(observed[key] for key in ("input", "output", "cacheRead", "cacheWrite"))
    if any(usage[key] != value for key, value in observed.items()):
        raise ValueError("Source target usage differs from actual provider responses")
    return json.loads(canonical_bytes(trace))


class PiSourceTargetAgent(Agent):
    """A fresh native Pi source runtime per public Diana task/sample."""

    name = _AGENT_NAME
    version = "1"

    def setup(self, config):
        required = {
            "source_files",
            "artifact_sha256",
            "source_sha256",
            "target",
            "target_identity",
            "harness",
            "execution_context",
            "target_event_log",
            "execution_owner",
        }
        if (
            not isinstance(config, dict)
            or set(config) - (required | {"api_key"})
            or not required <= set(config)
        ):
            raise ValueError("Unexpected source Pi execution configuration")
        if not isinstance(config["source_files"], dict) or any(
            not isinstance(path, str) or not isinstance(text, str)
            for path, text in config["source_files"].items()
        ):
            raise ValueError("Source Pi requires retained UTF-8 modules")
        self.files = {path: text.encode() for path, text in config["source_files"].items()}
        self.artifact_sha256 = _hash(config["artifact_sha256"], "artifact")
        self.source_sha256 = _hash(config["source_sha256"], "source")
        if digest(_file_digests(self.files)) != self.source_sha256:
            raise ValueError("Source Pi files differ from the retained artifact")
        self.target = _load_config(config["target"])
        self.harness = PiSourceTargetConfig(**config["harness"])
        self.target_identity = config["target_identity"]
        runner = PiSourceTargetRunner(self.target, self.harness)
        if canonical_bytes(runner.identity) != canonical_bytes(self.target_identity):
            raise ValueError("Source Pi runtime identity changed")
        self.api_key = config.get("api_key")
        if self.target.api_key_env:
            if not isinstance(self.api_key, str) or not self.api_key:
                raise ValueError("Source Pi API key must be injected by the evaluator")
        elif self.api_key is not None:
            raise ValueError("Codex source Pi may not receive an unrelated API key")
        self.execution_context = config["execution_context"]
        if not isinstance(self.execution_context, str) or not self.execution_context.strip():
            raise ValueError("Source Pi requires its public execution contract")
        self.owner = config["execution_owner"]
        if not isinstance(self.owner, str) or not re.fullmatch(
            r"hebe-source-[a-f0-9]{32}", self.owner
        ):
            raise ValueError("Source Pi execution owner is invalid")
        self.event_path = Path(config["target_event_log"])
        if (
            not self.event_path.is_absolute()
            or self.event_path.is_symlink()
            or not self.event_path.is_file()
            or self.event_path.name != self.owner + ".jsonl"
        ):
            raise ValueError("Source Pi event log must be controller-reserved")

    def solve(self, task, sandbox=None):
        if (
            task.ground_truth is not None
            or task.metadata
            or task.attachments
            or sandbox is not None
        ):
            raise ValueError("Source Pi accepts only a public text task")
        started = time.monotonic()
        public = {"problem": task.problem + "\n\n" + self.execution_context}
        target = self.target
        previous = os.environ.get(_PRIVATE_KEY_ENV)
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
                runner = PiSourceTargetRunner(target, self.harness)
                record(
                    {
                        "type": "source_target_started",
                        "task_id": task.task_id,
                        "source_sha256": self.source_sha256,
                    }
                )
                result = runner.run(self.files, public, output_root=Path.cwd(), on_event=record)
                trace = _project_trace(
                    {
                        "schema": _TRACE_SCHEMA,
                        "artifact_sha256": self.artifact_sha256,
                        "source_sha256": result.source_sha256,
                        "source_files": _file_digests(self.files),
                        "answer_sha256": result.answer_sha256,
                        "generated_source": result.answer,
                        "public_input": public,
                        "runtime_identity": result.identity,
                        "broker_trace": result.trace,
                        "usage": result.usage,
                    },
                    target=self.target,
                    harness=self.harness,
                )
                if trace["source_sha256"] != self.source_sha256 or canonical_bytes(
                    result.identity
                ) != canonical_bytes(runner.identity):
                    raise ValueError("Source Pi ran different source or runtime bytes")
                record({"type": "source_target_complete", "answer_sha256": result.answer_sha256})
            except BaseException as exc:
                record({"type": "source_target_failed", "error_type": type(exc).__name__})
                raise
            finally:
                if self.api_key is not None:
                    if previous is None:
                        os.environ.pop(_PRIVATE_KEY_ENV, None)
                    else:
                        os.environ[_PRIVATE_KEY_ENV] = previous
        requests = trace["broker_trace"]["requests"]
        return AgentResponse(
            answer=result.answer,
            raw_output=result.answer,
            trajectory=[
                {"role": role, "content": json.dumps(request[key], sort_keys=True)}
                for request in requests
                for role, key in (("user", "context"), ("assistant", "response"))
            ],
            token_usage={
                "prompt_tokens": result.usage["input"]
                + result.usage["cacheRead"]
                + result.usage["cacheWrite"],
                "completion_tokens": result.usage["output"],
            },
            wall_time_sec=time.monotonic() - started,
            metadata={
                "target_source_trace": trace,
                "target_event_log": str(self.event_path),
                "target_call_id": call_id,
            },
            finish_reason="stop",
        )


AgentRegistry.register(_AGENT_NAME, PiSourceTargetAgent)


class PiSourceTargetDianaExecutor(DianaExecutor):
    """Bind immutable source payloads to a native, credential-free Pi child."""

    def __init__(
        self,
        output_root,
        envelope: EvaluationEnvelope,
        *,
        materializer: SourceWorkspaceMaterializer,
        target: PiOptimizerConfig,
        harness: PiSourceTargetConfig,
        execution_context: str,
    ):
        if (
            target.timeout_seconds is None
            or target.require_tool_call
            or target.isolate_process_group
        ):
            raise ValueError(
                "Source Pi requires finite timeout_seconds, require_tool_call=false and "
                "isolate_process_group=false"
            )
        if (
            not isinstance(execution_context, str)
            or not execution_context.strip()
            or len(execution_context.encode()) > 65536
        ):
            raise ValueError("Source Pi requires a bounded public execution contract")
        if (
            envelope.configuration.get("max_concurrent", 1) != 1
            or type(envelope.configuration.get("max_concurrent", 1)) is not int
        ):
            raise ValueError("Source Pi evaluation requires max_concurrent=1")
        if (
            envelope.configuration["benchmark_name"] != "evox_native"
            or envelope.configuration["scorer_name"] != "evox_native"
            or envelope.public_metadata_keys
            or envelope.scorer_credential_env
        ):
            raise ValueError("Source Pi requires its protected original native verifier")
        benchmark = envelope.configuration["benchmark_config"]
        if set(benchmark) != {"task", "authority"} or set(
            envelope.configuration["scorer_config"]
        ) != {"native", "runtime_identity"}:
            raise ValueError("Source Pi requires exact native benchmark/scorer bindings")
        validate_native_task(benchmark["task"], benchmark["authority"])
        native = NativeProgramConfig(**envelope.configuration["scorer_config"]["native"])
        with closing(NativePythonRunner(native)) as candidate_runtime:
            actual_runtime = candidate_runtime.preflight()
        if canonical_bytes(actual_runtime) != canonical_bytes(
            envelope.configuration["scorer_config"]["runtime_identity"]
        ):
            raise ValueError("Generated-program native runtime changed")
        minimum = envelope.configuration.get("num_samples", 1) * (
            min(target.timeout_seconds, harness.timeout_seconds) + native.timeout_seconds + 30
        )
        if envelope.timeout_seconds is not None and envelope.timeout_seconds <= minimum:
            raise ValueError(
                "Evaluation timeout must cover all source harness and solver executions"
            )
        for selector in materializer.policy.allowed_selectors:
            if (
                selector.operation != "replace_file"
                or not selector.path.endswith((".mjs", ".js"))
                or "node_modules" in Path(selector.path).parts
            ):
                raise ValueError("Pi source mutation permits only allowlisted JavaScript modules")
        node = shutil.which(target.node) or target.node
        self.target = _load_config(
            _config_record(
                replace(
                    target,
                    node=str(Path(node).resolve()),
                    sdk_path=Path(target.sdk_path).resolve() if target.sdk_path else None,
                )
            )
        )
        self.materializer, self.harness, self.execution_context = (
            materializer,
            harness,
            execution_context,
        )
        credentials = {"api_key": self.target.api_key_env} if self.target.api_key_env else {}
        if envelope.credential_env and dict(envelope.credential_env) != credentials:
            raise ValueError("Source Pi credentials differ from the fixed target binding")
        imports = tuple(dict.fromkeys((*envelope.imports, __name__)))
        super().__init__(
            output_root, replace(envelope, imports=imports, credential_env=credentials)
        )
        policy = materializer.policy
        self.source_runtime = PiSourceTargetRunner(self.target, harness).identity
        self.identity.update(
            source_executor="pi_native_source",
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
            source_harness=asdict(harness),
            source_target_runtime=self.source_runtime,
            source_target=_config_record(self.target),
            execution_context=execution_context,
            execution_isolation="candidate-source-native-model-broker-and-solver-native-rpc",
            native_cleanup="controller-owned-pid-created-plus-worker-process-group",
            cost_coverage={
                "wall_seconds": "measured",
                "tokens": "provider-reported",
                "model_calls": (
                    "completed-record trusted-broker receipts; failed attempts unavailable"
                ),
                "tool_calls": (
                    "completed-record provider toolCall blocks; failed attempts unavailable"
                ),
            },
        )
        # Auth file location is execution input, not portable public identity.
        self.identity["source_target"]["codex_auth_file"] = None
        self.identity["source_auth_path_digest"] = (
            digest(str(self.target.codex_auth_file)) if self.target.codex_auth_file else None
        )
        self.identity = json.loads(canonical_bytes(self.identity))
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def _validate_records(self, result, payload, files):
        traces = []
        for row in result["records"]:
            trace = _project_trace(
                row.get("metadata", {}).get("target_source_trace"),
                target=self.target,
                harness=self.harness,
            )
            if (
                trace["artifact_sha256"] != hashlib.sha256(payload.content).hexdigest()
                or trace["source_files"] != _file_digests(files)
                or trace["source_sha256"] != digest(_file_digests(files))
                or trace["public_input"]
                != {
                    "problem": _public_problem(row, self.envelope) + "\n\n" + self.execution_context
                }
                or canonical_bytes(trace["runtime_identity"])
                != canonical_bytes(self.source_runtime)
                or row.get("score_metadata", {}).get("source_sha256") != trace["answer_sha256"]
            ):
                raise ValueError("Source target/scored program differs from retained CAS execution")
            traces.append(trace)
        return traces

    def execute(self, payload, *, candidate_id, timeout_s=None):
        deadline = Deadline(timeout_s)
        tree = self.materializer.load(payload)
        files = dict(tree.files)
        PiSourceTargetRunner(self.target, self.harness).validate_files(files)
        owner = "hebe-source-" + uuid.uuid4().hex
        directory = self.root / "target-events"
        directory.mkdir(mode=0o700, exist_ok=True)
        path = directory / (owner + ".jsonl")
        with path.open("x") as reserved:
            path.chmod(0o600)
            reserved.write(
                canonical_bytes(
                    {
                        "event": {
                            "type": "source_execution_reserved",
                            "artifact_sha256": hashlib.sha256(payload.content).hexdigest(),
                            "source_sha256": digest(_file_digests(files)),
                            "candidate_id": candidate_id,
                        }
                    }
                ).decode()
                + "\n"
            )
        material = {
            "name": _AGENT_NAME,
            "version": "1",
            "config": {
                "source_files": {name: value.decode("utf-8") for name, value in files.items()},
                "artifact_sha256": hashlib.sha256(payload.content).hexdigest(),
                "source_sha256": digest(_file_digests(files)),
                "target": _config_record(self.target),
                "target_identity": self.source_runtime,
                "harness": asdict(self.harness),
                "execution_context": self.execution_context,
                "target_event_log": str(path),
                "execution_owner": owner,
            },
        }
        evidence, result = self._run_material(
            payload, material, candidate_id=candidate_id, **deadline.kwargs()
        )
        if evidence.status != "complete":
            return evidence
        traces = self._validate_records(result, payload, files)
        return replace(
            evidence,
            cost=replace(
                evidence.cost,
                model_calls=sum(trace["usage"]["model_calls"] for trace in traces),
                tool_calls=sum(trace["usage"]["tool_calls"] for trace in traces),
            ),
        )


class PiSourceTargetTrainingFeedback(ScoredTrainingFeedback):
    """Expose measured source-model I/O only from authorized search executions."""

    @property
    def identity(self):
        return {
            **super().identity,
            "schema": "alphahebe.pi-source-training-feedback.v2",
            "target_source_trace": _TRACE_SCHEMA,
            "authority": "search",
        }

    def __call__(self, feedback):
        evidence = self.collector.evidence[feedback.candidate_id]
        if evidence.status != "complete":
            if (
                evidence.artifact_digest != feedback.artifact_digest
                or evidence.score != feedback.score
            ):
                raise ValueError("Failed source feedback differs from its recorded execution")
            return {
                "status": "failed",
                "score": None,
                "error": "Source harness execution did not complete; private diagnostics retained",
                "examples": [],
                "evidence_ids": [],
            }
        projected = super().__call__(feedback)
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((self.executor.root / reference[8:] / "result.json").read_text())
        repository = self.collector.repository
        execution = repository.get_execution(self.collector.execution_id_for(feedback.candidate_id))
        payload = repository.load_payload(execution.artifact_version_id)
        if hashlib.sha256(payload.content).hexdigest() != feedback.artifact_digest:
            raise ValueError("Source feedback artifact differs from its canonical execution")
        traces = self.executor._validate_records(
            result, payload, self.executor.materializer.load(payload).files
        )
        for example, trace in zip(projected["examples"], traces, strict=True):
            example["output"] = trace["generated_source"]
            example["target_source_trace"] = {
                key: trace[key]
                for key in (
                    "schema",
                    "artifact_sha256",
                    "source_sha256",
                    "source_files",
                    "answer_sha256",
                    "public_input",
                    "broker_trace",
                    "usage",
                )
            }
        return projected

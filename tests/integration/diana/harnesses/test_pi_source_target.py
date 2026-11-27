"""Constructed broker/Diana records test provenance, never model-quality claims."""

import hashlib
import json
import os
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.diana.harnesses import pi_source_target as module
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.pi.source_target import PiSourceTargetConfig, PiSourceTargetResult
from alphahebe.optimization.evidence import ExecutionEvidence

SOURCE = "def solve():\n    return 0.4\n"
FILES = {"harness.mjs": b"export default async ({submit}) => { submit('fixture'); };\n"}
HIDDEN = "PROTECTED_VERIFIER_VALUE_NOT_FOR_SOURCE"


def target():
    return PiOptimizerConfig(
        provider="constructed",
        model="target",
        api_key_env="SOURCE_TEST_KEY",
        thinking_level="medium",
        timeout_seconds=10,
        isolate_process_group=False,
    )


def trace(files=FILES, problem="PUBLIC\n\nFixed public contract", artifact="a" * 64):
    context = {"messages": [{"role": "user", "content": problem}]}
    response = {
        "provider": "constructed",
        "model": "target",
        "content": [{"type": "text", "text": SOURCE}],
        "usage": {"input": 2, "output": 3, "cacheRead": 0, "cacheWrite": 0},
    }
    sha = hashlib.sha256(SOURCE.encode()).hexdigest()
    checksums = module._file_digests(files)
    usage = {
        "input": 2,
        "output": 3,
        "cacheRead": 0,
        "cacheWrite": 0,
        "total": 5,
        "model_calls": 1,
        "tool_calls": 0,
        "reported_cost": None,
        "cost_basis": "unconfigured",
    }
    return {
        "schema": module._TRACE_SCHEMA,
        "artifact_sha256": artifact,
        "source_sha256": digest(checksums),
        "source_files": checksums,
        "answer_sha256": sha,
        "generated_source": SOURCE,
        "public_input": {"problem": problem},
        "runtime_identity": Runtime(target(), PiSourceTargetConfig()).identity,
        "broker_trace": {
            "schema": module._BROKER_TRACE_SCHEMA,
            "source_sha256": digest(checksums),
            "answer_sha256": sha,
            "requests": [
                {
                    "id": "model-000001",
                    "provider": "constructed",
                    "model": "target",
                    "thinking_level": "medium",
                    "request_sha256": digest(context),
                    "response_sha256": digest(response),
                    "context": context,
                    "response": response,
                }
            ],
            "submitted": {"answer_sha256": sha, "model_calls": 1, "tool_calls": 0},
        },
        "usage": usage,
    }


class Runtime:
    """No models or native processes: the trusted runner boundary is constructed."""

    calls = []

    def __init__(self, target, config):
        self.target, self.config = target, config

    @property
    def identity(self):
        return {
            "fixture": "CONSTRUCTED-runtime",
            "limits": asdict(self.config),
            "provider": self.target.provider,
            "model": self.target.model,
            "thinking_level": self.target.thinking_level,
        }

    def validate_files(self, files):
        assert self.config.entrypoint in files

    def run(self, files, public_input, *, output_root, on_event):
        self.calls.append((files, public_input, output_root))
        assert os.environ[module._PRIVATE_KEY_ENV] == "constructed-private-key"
        on_event({"type": "source_model_result", "fixture": "public"})
        value = trace(files, public_input["problem"])
        return PiSourceTargetResult(
            answer=SOURCE,
            answer_sha256=value["answer_sha256"],
            source_sha256=value["source_sha256"],
            trace=value["broker_trace"],
            usage=value["usage"],
            identity=self.identity,
        )


def materializer():
    return SourceWorkspaceMaterializer(
        "b" * 40,
        SourceMutationPolicy(frozenset({SourceSelector("harness.mjs", "replace_file")})),
    )


def envelope(**changes):
    return EvaluationEnvelope(
        {
            "benchmark_name": "evox_native",
            "scorer_name": "evox_native",
            "max_concurrent": 1,
            "benchmark_config": {"task": {"id": "constructed"}, "authority": "search"},
            "scorer_config": {
                "native": {"python": os.sys.executable, "timeout_seconds": 2},
                "runtime_identity": {"fixture": "CONSTRUCTED-solver"},
            },
            **changes,
        },
        timeout_seconds=100,
    )


@pytest.fixture
def constructed(monkeypatch):
    Runtime.calls = []
    monkeypatch.setattr(module, "PiSourceTargetRunner", Runtime)
    monkeypatch.setattr(module, "validate_native_task", lambda *args: None)
    monkeypatch.setattr(
        module,
        "NativePythonRunner",
        lambda config: SimpleNamespace(
            preflight=lambda: {"fixture": "CONSTRUCTED-solver"}, close=lambda: None
        ),
    )


def test_trace_recomputes_hashes_and_provider_usage():
    value = trace()
    assert module._project_trace(value, target=target(), harness=PiSourceTargetConfig()) == value


@pytest.mark.parametrize(
    "change",
    [
        "context",
        "response",
        "usage",
        "policy",
        "source",
        "answer",
        "tool-count",
        "usage-extra",
        "cost",
    ],
)
def test_tampered_source_receipts_fail_closed(change):
    value = trace()
    request = value["broker_trace"]["requests"][0]
    if change == "context":
        request["context"]["messages"] = []
    elif change == "response":
        request["response"]["content"][0]["text"] = "forged"
    elif change == "usage":
        value["usage"]["input"] += 1
    elif change == "policy":
        request["thinking_level"] = "off"
    elif change == "source":
        value["source_files"]["harness.mjs"] = "f" * 64
    elif change == "answer":
        value["generated_source"] += "# forged"
    elif change == "tool-count":
        request["response"]["content"].append({"type": "toolCall", "id": "real-tool"})
        request["response_sha256"] = digest(request["response"])
    elif change == "usage-extra":
        value["usage"]["private"] = HIDDEN
    else:
        value["usage"]["reported_cost"] = 0
        value["usage"]["cost_basis"] = "reported"
    with pytest.raises(ValueError):
        module._project_trace(value, target=target(), harness=PiSourceTargetConfig())


def test_source_agent_records_trusted_bytes_and_restores_credentials(
    tmp_path, constructed, monkeypatch
):
    owner = "hebe-source-" + "c" * 32
    event = tmp_path / (owner + ".jsonl")
    event.touch(mode=0o600)
    runtime = Runtime(target(), PiSourceTargetConfig())
    settings = {
        "source_files": {name: content.decode() for name, content in FILES.items()},
        "artifact_sha256": "a" * 64,
        "source_sha256": digest(module._file_digests(FILES)),
        "target": module._config_record(target()),
        "target_identity": runtime.identity,
        "harness": asdict(runtime.config),
        "execution_context": "Fixed public contract",
        "target_event_log": str(event),
        "execution_owner": owner,
        "api_key": "constructed-private-key",
    }
    monkeypatch.setenv(module._PRIVATE_KEY_ENV, "restore-original")
    agent = module.PiSourceTargetAgent()
    agent.setup(settings)
    response = agent.solve(BenchmarkTask("case", "PUBLIC", None))
    assert response.answer == SOURCE
    assert response.metadata["target_source_trace"]["source_files"] == module._file_digests(FILES)
    assert Runtime.calls[0][0] == FILES
    assert Runtime.calls[0][1] == {"problem": "PUBLIC\n\nFixed public contract"}
    assert os.environ[module._PRIVATE_KEY_ENV] == "restore-original"
    assert "constructed-private-key" not in json.dumps(response.metadata)
    with pytest.raises(ValueError, match="public text"):
        agent.solve(BenchmarkTask("case", "PUBLIC", HIDDEN))
    assert len(Runtime.calls) == 1


def test_source_executor_keeps_failed_evidence_null_and_uses_cas(
    tmp_path, constructed, monkeypatch
):
    adapter = materializer()
    payload = adapter.dump(SourceTree(adapter.revision, FILES))
    executor = module.PiSourceTargetDianaExecutor(
        tmp_path,
        envelope(),
        materializer=adapter,
        target=target(),
        harness=PiSourceTargetConfig(timeout_seconds=10),
        execution_context="Fixed public contract",
    )
    captured = []

    def failed(actual, material, **kwargs):
        captured.append((actual, material))
        return ExecutionEvidence(
            kwargs["candidate_id"],
            "failed",
            artifact_digest=hashlib.sha256(actual.content).hexdigest(),
            error="CONSTRUCTED source failed",
        ), None

    monkeypatch.setattr(executor, "_run_material", failed)
    result = executor.execute(payload, candidate_id="candidate")
    assert result.status == "failed" and result.score is None and result.rewards == ()
    actual, submitted = captured[0]
    assert actual == payload
    assert submitted["config"]["source_files"] == {
        name: content.decode() for name, content in FILES.items()
    }
    assert submitted["config"]["artifact_sha256"] == hashlib.sha256(payload.content).hexdigest()
    assert executor.identity["source_executor"] == "pi_native_source"


def test_source_executor_rejects_changed_scored_program_and_counts_receipts(
    tmp_path, constructed, monkeypatch
):
    adapter = materializer()
    payload = adapter.dump(SourceTree(adapter.revision, FILES))
    executor = module.PiSourceTargetDianaExecutor(
        tmp_path,
        envelope(),
        materializer=adapter,
        target=target(),
        harness=PiSourceTargetConfig(),
        execution_context="Fixed public contract",
    )
    public_row = {"task_id": "evox_constructed", "problem": "PUBLIC"}
    projected = module._public_problem(public_row, envelope())
    assert "Public execution contract:" in projected
    value = trace(
        problem=projected + "\n\nFixed public contract",
        artifact=hashlib.sha256(payload.content).hexdigest(),
    )
    row = {
        **public_row,
        "score_metadata": {"source_sha256": value["answer_sha256"]},
        "metadata": {"target_source_trace": value},
    }
    evidence = ExecutionEvidence(
        "candidate",
        "complete",
        artifact_digest=hashlib.sha256(payload.content).hexdigest(),
        score=0.4,
    )
    monkeypatch.setattr(
        executor, "_run_material", lambda *args, **kwargs: (evidence, {"records": [row]})
    )
    result = executor.execute(payload, candidate_id="candidate")
    assert result.cost.model_calls == 1 and result.cost.tool_calls == 0
    row["score_metadata"]["source_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="scored program"):
        executor.execute(payload, candidate_id="candidate")


def test_source_executor_never_accepts_metadata_or_shortened_budget(tmp_path, constructed):
    args = dict(
        materializer=materializer(),
        target=target(),
        harness=PiSourceTargetConfig(),
        execution_context="public",
    )
    with pytest.raises(ValueError, match="protected original"):
        module.PiSourceTargetDianaExecutor(
            tmp_path, replace(envelope(), public_metadata_keys=("private",)), **args
        )
    with pytest.raises(ValueError, match="timeout"):
        module.PiSourceTargetDianaExecutor(
            tmp_path, replace(envelope(), timeout_seconds=20), **args
        )


def test_unbounded_outer_evaluation_retains_finite_source_and_model_limits(tmp_path, constructed):
    harness = PiSourceTargetConfig()
    executor = module.PiSourceTargetDianaExecutor(
        tmp_path,
        replace(envelope(), timeout_seconds=None),
        materializer=materializer(),
        target=target(),
        harness=harness,
        execution_context="public",
    )
    assert executor.envelope.timeout_seconds is None
    assert executor.identity["timeout_seconds"] is None
    assert executor.target.timeout_seconds == 10
    assert executor.harness.timeout_seconds == harness.timeout_seconds


def test_failed_source_feedback_needs_no_fabricated_trace_or_score():
    evidence = ExecutionEvidence("candidate", "failed", artifact_digest="a" * 64, error=HIDDEN)
    collector = SimpleNamespace(authority="search", evidence={"candidate": evidence})
    executor = SimpleNamespace(envelope=envelope())
    feedback = module.PiSourceTargetTrainingFeedback(collector, executor)(evidence)
    assert feedback["status"] == "failed" and feedback["score"] is None
    assert feedback["examples"] == [] and feedback["evidence_ids"] == []
    assert HIDDEN not in json.dumps(feedback)
    collector.authority = "promotion"
    with pytest.raises(ValueError, match="Only search"):
        module.PiSourceTargetTrainingFeedback(collector, executor)

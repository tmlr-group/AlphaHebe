"""Checkpoint-Pi worker dispatch and cancellation; no model or container fixtures."""

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphacore.execution.owned_process import ProcessGroupCleanupError

pytest.importorskip("alphadiana")

from alphadiana.benchmarks.base import BenchmarkTask
from alphadiana.harness.registry import AgentRegistry

from alphahebe.integrations.diana._internal import native_training
from alphahebe.integrations.diana.models import deepseek as deepseek_training
from alphahebe.integrations.diana.models import pi as pi_training
from alphahebe.integrations.diana.runtime import execution, worker
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope


@pytest.fixture(
    params=[pi_training.PiCheckpointHarness, deepseek_training.DeepSeekCheckpointHarness]
)
def bound_harness(request):
    return request.param


@pytest.fixture
def worker_request(tmp_path, monkeypatch, bound_harness):
    monkeypatch.setattr(worker, "verify_runtime", lambda **_: {})
    monkeypatch.setattr(worker, "implementation_identity", lambda: {})
    monkeypatch.setattr(worker, "plugin_identity", lambda _: {})
    monkeypatch.setattr(AgentRegistry, "_registry", dict(AgentRegistry._registry))
    AgentRegistry.register(bound_harness.name, bound_harness)
    native_training.record_execution(tmp_path, "a" * 32)
    return {
        "runtime": {},
        "implementation": {},
        "plugin_code": {},
        "imports": [],
        "evaluation": {"benchmark_name": "fixture", "scorer_name": "fixture"},
        "agent": {
            "name": bound_harness.name,
            "version": "1",
            "config": {"hebe_checkpoint_contract": "v1"},
        },
        "execution_id": "a" * 32,
        "output_dir": str(tmp_path / "traces"),
        "public_metadata_keys": ["sample_index"],
    }


def test_pi_worker_binds_execution_and_preserves_public_projection(
    worker_request, monkeypatch, bound_harness
):
    import alphadiana.workflows.config.experiment_config as config_module
    import alphadiana.workflows.runner as runner_module

    request = worker_request
    calls = []
    private = BenchmarkTask(
        "task", "public", "protected", metadata={"sample_index": 0, "private": "hidden"}
    )

    @dataclass
    class Summary:
        completed: int = 1

    class Runner:
        def __init__(self, config):
            self.config = config
            self.agent = AgentRegistry.get(config.agent_name)()
            self.benchmark = SimpleNamespace(load_tasks=lambda _: [private])
            self.result_store = SimpleNamespace(load=lambda: [], load_manifest=lambda: {})

        def setup(self):
            self.agent.setup(self.config.agent_config)

        def run(self):
            self.agent.solve(private)
            return Summary()

        def teardown(self):
            self.agent.teardown()

    def setup(self, config):
        assert config["_execution_id"] == request["execution_id"]
        lease = json.loads(
            (Path(request["output_dir"]).parent / "native-execution.json").read_text()
        )
        assert lease == {"execution_id": config["_execution_id"]}
        calls.append("setup")

    def solve(self, task, sandbox=None):
        assert task.ground_truth is None
        assert task.metadata == {"sample_index": 0}
        assert task.problem == "public"
        calls.append("solve")

    monkeypatch.setattr(
        config_module,
        "ExperimentConfig",
        lambda **kwargs: SimpleNamespace(**kwargs, benchmark_config={}),
    )
    monkeypatch.setattr(runner_module, "Runner", Runner)
    monkeypatch.setattr(bound_harness, "setup", setup)
    monkeypatch.setattr(bound_harness, "solve", solve)
    monkeypatch.setattr(bound_harness, "teardown", lambda self: calls.append("teardown"))
    result = worker.run_request(request)
    assert result["summary"]["completed"] == 1
    assert calls == ["setup", "solve", "teardown"]
    assert private.ground_truth == "protected"
    assert private.metadata["private"] == "hidden"


@pytest.mark.parametrize(
    "fault", ["registry", "contract", "missing-lease", "lease", "execution-id"]
)
def test_pi_worker_rejects_foreign_authority_before_runner_setup(
    worker_request, monkeypatch, fault, bound_harness
):
    import alphadiana.workflows.runner as runner_module

    request = worker_request

    def runner(*args, **kwargs):
        pytest.fail("invalid Pi authority reached the Runner")

    monkeypatch.setattr(runner_module, "Runner", runner)
    lease = Path(request["output_dir"]).parent / "native-execution.json"
    if fault == "registry":

        class ForeignPi(bound_harness):
            pass

        AgentRegistry.register(bound_harness.name, ForeignPi)
    elif fault == "contract":
        request["agent"]["config"].pop("hebe_checkpoint_contract")
    elif fault == "missing-lease":
        lease.unlink()
    elif fault == "lease":
        lease.write_text(json.dumps({"execution_id": "b" * 32}))
    else:
        request["execution_id"] = "grpo-step-1"
    with pytest.raises((ValueError, FileNotFoundError)):
        worker.run_request(request)


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker process-group cancellation")
@pytest.mark.parametrize(
    "mode", ["complete", "failure", "timeout", "cancel", "group-cleanup-fails"]
)
def test_pi_executor_persists_lease_before_dispatch_and_always_cleans(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(execution, "verify_runtime", lambda **_: {})
    monkeypatch.setattr(execution, "implementation_identity", lambda: {})
    monkeypatch.setattr(execution, "plugin_identity", lambda _: {})
    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "fixture"})
    executor = DianaExecutor(tmp_path / "private", envelope)
    observed = {}
    cleanups = []
    events = []

    def cleanup(directory):
        lease = json.loads((directory / "native-execution.json").read_text())
        assert lease["execution_id"] == observed["execution_id"]
        cleanups.append(directory)
        events.append("native-cleanup")

    monkeypatch.setattr(native_training, "cleanup_execution", cleanup)

    def run_owned(command, **kwargs):
        body = json.loads(Path(command[-2]).read_text())
        observed.update(body)
        directory = Path(body["output_dir"]).parent
        lease = json.loads((directory / "native-execution.json").read_text())
        assert lease == {"execution_id": body["execution_id"]}
        assert re.fullmatch(r"[0-9a-f]{32}", body["execution_id"])
        assert kwargs["cwd"] == directory
        assert kwargs["terminate_grace"] == 0
        events.append("lease-before-dispatch")
        kwargs["on_spawn"](123)
        record = json.loads((directory / "execution.json").read_text())
        assert record["worker_timeout_seconds"] == kwargs["timeout"]
        events.append("worker-recorded")
        if mode == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if mode == "cancel":
            raise KeyboardInterrupt("cancelled")
        if mode == "group-cleanup-fails":
            raise ProcessGroupCleanupError("process cleanup denied")
        Path(command[-1]).write_text(
            json.dumps(
                {
                    "runtime": {},
                    "dataset_digest": "d" * 64,
                    "records": [
                        {"task_id": "task", "sample_index": 0, "score": 1.0, "correct": True}
                    ],
                    "summary": {"failed": 0, "completed": 1, "mean_score": 1.0, "total_tokens": {}},
                    "manifest": {
                        "expected_task_ids": ["task"],
                        "num_samples": 1,
                        "expected_sample_count": 1,
                    },
                }
            )
        )
        return subprocess.CompletedProcess(command, 1 if mode == "failure" else 0)

    monkeypatch.setattr(execution, "run_process_group", run_owned)
    payload = DianaAgentConfigCodec().dump({"name": "hebe_pi", "version": "1", "config": {}})
    if mode == "cancel":
        with pytest.raises(KeyboardInterrupt, match="cancelled"):
            executor.execute(payload, candidate_id="candidate")
    else:
        evidence = executor.execute(payload, candidate_id="candidate")
        assert evidence.status == ("complete" if mode == "complete" else "failed")
        if mode != "complete":
            expected_error = {
                "failure": "RuntimeError",
                "timeout": "TimeoutExpired",
                "group-cleanup-fails": "ProcessGroupCleanupError",
            }[mode]
            assert f"({expected_error})" in evidence.error
    assert events == ["lease-before-dispatch", "worker-recorded", "native-cleanup"]
    assert cleanups == [executor.root / observed["execution_id"]]
    assert not list(executor.root.rglob("request.json"))

"""Real process timeout/exit tests; no simulated training success is claimed."""

import json
import os
import select
import signal
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime import jobs
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.sft.selection import SFTSelection


def request_and_backend(tmp_path):
    root = tmp_path / "baseline"
    root.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (root / name).write_text(name)
    model = ModelCheckpoint.capture(
        root, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    plan = SamplingPlan("test", model.policy, ("train",), 2, 4, 1.0, 0)
    request = ModelTrainingRequest("sft", model, plan, 1, 0.001, 2, 64, SFTSelection("all_valid"))
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "train", "problem": "public", "answer": "training-only-answer"}]
            },
        }
    )
    backend = jobs.VerlTrainingBackend(
        sys.executable,
        tmp_path / "jobs",
        envelope,
        gpu="0",
        timeout_seconds=1,
        harness=ModelHarnessConfig("hebe_local_model"),
    )
    return request, backend


def test_timeout_kills_owned_child_group(tmp_path, monkeypatch):
    request, backend = request_and_backend(tmp_path)
    real_popen = subprocess.Popen
    pid_file = tmp_path / "child.pid"
    script = (
        "import pathlib,subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)"
    )
    monkeypatch.setattr(
        jobs.subprocess,
        "Popen",
        lambda args, **kwargs: real_popen([sys.executable, "-c", script, str(pid_file)], **kwargs),
    )
    with pytest.raises(subprocess.TimeoutExpired):
        backend.train(request, job_id="timeout-test")
    monkeypatch.undo()
    pid = int(pid_file.read_text())
    for _ in range(30):
        probe = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], text=True, capture_output=True
        )
        if not probe.stdout.strip() or probe.stdout.strip().startswith("Z"):
            break
        time.sleep(0.05)
    else:
        pytest.fail(f"owned child {pid} survived timeout cleanup")
    assert not (backend.root / "timeout-test" / "receipt.json").exists()


def test_native_failure_is_not_a_completed_result(tmp_path, monkeypatch):
    request, backend = request_and_backend(tmp_path)
    real_popen = subprocess.Popen
    monkeypatch.setattr(
        jobs.subprocess,
        "Popen",
        lambda args, **kwargs: real_popen([sys.executable, "-c", "raise SystemExit(7)"], **kwargs),
    )
    with pytest.raises(RuntimeError, match="failed"):
        backend.train(request, job_id="failed-job")


@pytest.mark.parametrize("filename", ["job.json", "job.log"])
def test_startup_write_failure_does_not_spawn_worker(tmp_path, monkeypatch, filename):
    request, backend = request_and_backend(tmp_path)
    original_open = Path.open
    failure = OSError("startup storage failure")

    def fail_open(path, *args, **kwargs):
        if path.name == filename:
            raise failure
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_open)
    monkeypatch.setattr(
        jobs.subprocess,
        "Popen",
        lambda *a, **k: pytest.fail("worker started before durable input/log"),
    )
    with pytest.raises(OSError) as raised:
        backend.train(request, job_id="startup-failure")
    assert raised.value is failure


def test_process_record_failure_reaps_owned_child_group(tmp_path, monkeypatch):
    request, backend = request_and_backend(tmp_path)
    original_popen = subprocess.Popen
    original_write = Path.write_text
    failure = OSError("process record storage failure")
    read_fd, write_fd = os.pipe()
    processes = []
    child_pid = None
    script = (
        "import os,subprocess,sys,time; "
        "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
        "os.write(int(sys.argv[1]),str(child.pid).encode()); time.sleep(60)"
    )

    def spawn(args, **kwargs):
        nonlocal child_pid
        process = original_popen(
            [sys.executable, "-c", script, str(write_fd)], pass_fds=(write_fd,), **kwargs
        )
        processes.append(process)
        ready, _, _ = select.select([read_fd], [], [], 5)
        assert ready, "worker did not acknowledge its live child"
        child_pid = int(os.read(read_fd, 64))
        return process

    def fail_record(path, *args, **kwargs):
        if path.name == "process.json":
            raise failure
        return original_write(path, *args, **kwargs)

    try:
        monkeypatch.setattr(jobs.subprocess, "Popen", spawn)
        monkeypatch.setattr(Path, "write_text", fail_record)
        with pytest.raises(OSError) as raised:
            backend.train(request, job_id="record-failure")
        monkeypatch.undo()
        assert raised.value is failure
        assert len(processes) == 1 and processes[0].poll() is not None
        assert child_pid is not None
        for _ in range(50):
            probe = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(child_pid)], capture_output=True, text=True
            )
            assert probe.returncode in (0, 1) and not probe.stderr.strip(), probe
            if not probe.stdout.strip() or probe.stdout.strip().startswith("Z"):
                break
            time.sleep(0.02)
        else:
            pytest.fail(f"owned child {child_pid} survived process-record failure")
        assert not (backend.root / "record-failure" / "receipt.json").exists()
    finally:
        # Also reclaim the witness when testing the unrepaired implementation.
        monkeypatch.undo()
        os.close(read_fd)
        os.close(write_fd)
        for process in processes:
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)


def test_explicit_allocator_strategy_reaches_training_child(tmp_path, monkeypatch):
    request, backend = request_and_backend(tmp_path)
    backend.allocator_strategy = "expandable_segments"
    observed = {}

    def spawn(args, **kwargs):
        observed.update(kwargs["env"])
        assert kwargs["terminate_grace"] == 10
        assert kwargs["cleanup_timeout"] == 30
        kwargs["on_spawn"](123)
        return subprocess.CompletedProcess(args, 1)

    monkeypatch.setenv("PRIVATE_TOKEN", "must-not-leak")
    monkeypatch.setattr(jobs, "run_process_group", spawn)
    with pytest.raises(RuntimeError, match="failed"):
        backend.train(request, job_id="allocator-test")
    assert observed["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert observed["PATH"].split(os.pathsep)[0] == str(backend.python.parent)
    assert "PRIVATE_TOKEN" not in observed
    assert backend.public_identity["allocator_strategy"] == "expandable_segments"


def test_rejects_unknown_allocator_strategy(tmp_path):
    _, backend = request_and_backend(tmp_path)
    with pytest.raises(ValueError, match="allocator strategy"):
        jobs.VerlTrainingBackend(
            backend.python,
            backend.root,
            backend.envelope,
            gpu="0",
            allocator_strategy="unknown",
        )


def test_grpo_container_cleanup_survives_process_cleanup_error(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.models import opencode_worker

    request, backend = request_and_backend(tmp_path)
    request = replace(request, algorithm="grpo", data_selection=None)
    backend.harness = ModelHarnessConfig("hebe_opencode")
    cleaned = []
    monkeypatch.setattr(opencode_worker, "cleanup_worker", cleaned.append)

    def spawn(*args, **kwargs):
        directory = kwargs["cwd"] / "native" / "sampling" / "step-1"
        directory.mkdir(parents=True)
        (directory / "opencode-worker.json").write_text('{"pid":123}')
        raise PermissionError("process cleanup denied")

    monkeypatch.setattr(jobs, "run_process_group", spawn)
    with pytest.raises(PermissionError, match="cleanup denied"):
        backend.train(request, job_id="cleanup-failure")
    assert cleaned == [backend.root / "cleanup-failure" / "native" / "sampling" / "step-1"]


def test_grpo_cleanup_checks_every_worker_and_keeps_training_error(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.models import opencode_worker

    request, backend = request_and_backend(tmp_path)
    request = replace(request, algorithm="grpo", data_selection=None)
    backend.harness = ModelHarnessConfig("hebe_opencode")
    cleaned = []

    def cleanup(directory):
        cleaned.append(directory.name)
        if directory.name == "first":
            raise ValueError("invalid worker lease")

    def spawn(*_args, **kwargs):
        sampling = kwargs["cwd"] / "native" / "sampling" / "step-1"
        for worker in ("first", "second"):
            directory = sampling / worker
            directory.mkdir(parents=True)
            (directory / "opencode-worker.json").write_text("{}")
        raise PermissionError("training process cleanup denied")

    monkeypatch.setattr(opencode_worker, "cleanup_worker", cleanup)
    monkeypatch.setattr(jobs, "run_process_group", spawn)
    with pytest.raises(PermissionError, match="training process cleanup denied"):
        backend.train(request, job_id="multi-worker")
    assert cleaned == ["first", "second"]


@pytest.mark.parametrize("job_id", ["../escape", "/absolute", "a/b", "", "a\\b"])
def test_unsafe_job_id_fails_before_writes(tmp_path, job_id):
    request, backend = request_and_backend(tmp_path)
    with pytest.raises(ValueError, match="safe label"):
        backend.train(request, job_id=job_id)
    assert not backend.root.exists()


def test_training_identity_does_not_publish_answers(tmp_path):
    _, backend = request_and_backend(tmp_path)
    assert "training-only-answer" not in str(backend.public_identity)


def test_job_output_must_not_modify_baseline(tmp_path):
    request, backend = request_and_backend(tmp_path)
    backend.root = Path(request.checkpoint.directory)
    with pytest.raises(ValueError, match="baseline"):
        backend.train(request, job_id="job")
    request.checkpoint.verify()


def test_sft_missing_harness_fails_without_creating_job(tmp_path):
    request, backend = request_and_backend(tmp_path)
    backend.harness = None
    with pytest.raises(ValueError, match="explicit Diana harness"):
        backend.train(request, job_id="missing-harness")
    assert not backend.root.exists()


def test_insufficient_selection_is_saved_without_starting_trainer(tmp_path, monkeypatch):
    from alphahebe.backends.verl.runtime import job_worker

    request, backend = request_and_backend(tmp_path)
    request = replace(request, data_selection=SFTSelection("score_threshold", score_threshold=2))
    batch = TrainingBatch(
        request.sampling,
        tuple(
            TrainingSample(
                "test",
                "train",
                index,
                request.checkpoint.policy,
                (TokenTurn((1,), (2,), (1,)),),
                float(index),
                index == 1,
            )
            for index in range(2)
        ),
    )
    monkeypatch.setattr(job_worker, "verify_runtime", lambda: {})
    monkeypatch.setattr(job_worker, "preflight_training", lambda _, **kwargs: None)
    monkeypatch.setattr(job_worker.DianaTrainingSampler, "sample", lambda *args, **kwargs: batch)
    monkeypatch.setattr(
        job_worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("trainer must not launch")
    )
    output = tmp_path / "private-job"
    output.mkdir()
    monkeypatch.chdir(output)
    body = {
        "schema": "alphahebe.training-job.v2",
        "job_id": "selection-test",
        "request": asdict(request),
        "training_envelope": asdict(backend.envelope),
        "output_dir": str(output),
        "harness": asdict(backend.harness),
    }
    with pytest.raises(ValueError, match="insufficient"):
        job_worker.run_job(body)
    report = json.loads((output / "selection.json").read_text())
    assert report["status"] == "insufficient" and report["selected_count"] == 0
    assert len(report["decisions"]) == 2
    assert (output / "source-batch.json").is_file()
    assert not (output / "native").exists()
    assert not (output / "receipt.json").exists()


@pytest.mark.parametrize(
    ("algorithm", "legacy_receipt", "distributed"),
    [(name, legacy, False) for name in ("sft", "grpo", "codapo") for legacy in (False, True)]
    + [("sft", False, True), ("grpo", False, True)],
)
def test_worker_receipt_transports_measured_cost(
    tmp_path, monkeypatch, algorithm, legacy_receipt, distributed
):
    """Constructed trainers exercise worker → receipt → backend, not GPU numerics."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from alphahebe.backends.verl.runtime import job_worker

    request, backend = request_and_backend(tmp_path)
    request = replace(
        request,
        algorithm=algorithm,
        total_steps=2,
        micro_batch_size=1,
        data_selection=SFTSelection("success_only") if algorithm == "sft" else None,
        codapo=CoDaPOConfig() if algorithm == "codapo" else None,
    )
    runtime = {}
    worker_proof = None
    if distributed:
        from alphahebe.backends.verl.runtime.distributed import DistributedTraining
        from alphahebe.runs.provenance import implementation_identity

        backend.distributed = DistributedTraining(
            nodes=("10.0.0.1", "10.0.0.2"),
            gpus_per_node=1,
            shared_root=str(tmp_path),
            ray_address="10.0.0.1:6379",
            sft_launcher=("fixture-launcher",),
        )
        runtime = {"implementation": implementation_identity(), "commits": {}, "dependencies": {}}
        monkeypatch.setattr(
            "alphahebe.runs.provenance.implementation_identity", lambda: runtime["implementation"]
        )
        worker_proof = {
            "topology": backend.distributed.to_dict(),
            "driver_runtime": runtime,
            "workers": [
                {
                    "address": node,
                    "node_id": f"fixture-node-{i}",
                    "hostname": "same-container-name",
                    "gpus": 1,
                    "runtime": runtime,
                }
                for i, node in enumerate(backend.distributed.nodes)
            ],
        }
    if algorithm != "sft":
        backend.harness = None
    batch = TrainingBatch(
        request.sampling,
        tuple(
            TrainingSample(
                "test",
                "train",
                index,
                request.checkpoint.policy,
                (TokenTurn((1, 2), (3, 4), (1, 0), (-0.1, -0.2)),) * (2 - index),
                float(index),
                index == 1,
            )
            for index in range(2)
        ),
    )
    clock = iter((10.0, 12.5))
    monkeypatch.setattr(job_worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(job_worker, "verify_runtime", lambda: runtime)
    monkeypatch.setattr(job_worker, "preflight_training", lambda _, **kwargs: None)
    monkeypatch.setattr(job_worker.DianaTrainingSampler, "sample", lambda *a, **k: batch)

    def native_result():
        output = Path.cwd() / "native"
        output.mkdir()
        for name in ("request.json", "resolved-config.yaml"):
            (output / name).write_text("{}")
        result = {
            "status": "complete",
            "algorithm": algorithm,
            "completed_steps": 2,
            "parent_policy": asdict(request.checkpoint.policy),
            "checkpoint": asdict(request.checkpoint),
            "runtime": {"fixture": True}
            if not distributed
            else {**runtime, "distributed": worker_proof},
        }
        if distributed:
            (output / "distributed-workers.json").write_text(json.dumps(worker_proof))
        if algorithm != "sft":
            import hashlib

            (output / "models").mkdir()
            (output / "ray-runtime.json").write_text("{}")
            result["rounds"] = []
            for step in (1, 2):
                directory = output / "sampling" / f"step-{step}"
                directory.mkdir(parents=True)
                data = json.dumps(batch.to_dict()).encode()
                batch_hash = hashlib.sha256(data).hexdigest()
                entry = {"step": step}
                if algorithm == "codapo":
                    entry["captures"] = []
                    for capture_index in range(step):
                        capture = directory / f"capture-{capture_index}"
                        capture.mkdir()
                        (capture / "batch.json").write_bytes(data)
                        entry["captures"].append(
                            {
                                "batch_path": f"{capture.name}/batch.json",
                                "batch_sha256": batch_hash,
                            }
                        )
                else:
                    (directory / "batch.json").write_bytes(data)
                    entry["batch_sha256"] = batch_hash
                (directory / "identity.json").write_text("{}")
                (output / f"numeric-step-{step}.npz").write_bytes(b"fixture")
                (output / "models" / f"step-{step}.json").write_text(
                    json.dumps(asdict(request.checkpoint))
                )
                result["rounds"].append(entry)
        (output / "result.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(job_worker.subprocess, "run", lambda *a, **k: native_result())
    # Patch the supported historical export's actual function. The old and
    # canonical modules share this object; replacing only a sys.modules key
    # would not substitute the backend's explicitly owned import.
    from alphahebe.backends.verl.on_policy import grpo

    def run_on_policy(body, *, distributed=None):
        assert distributed == backend.distributed
        if algorithm == "codapo":
            assert body["algorithm"] == "codapo" and body["codapo"] == asdict(request.codapo)
        return native_result()

    monkeypatch.setattr(grpo, "run_request", run_on_policy)

    def spawn(args, **kwargs):
        kwargs["on_spawn"](123)
        with monkeypatch.context() as context:
            context.chdir(kwargs["cwd"])
            context.setenv("CUDA_VISIBLE_DEVICES", kwargs["env"]["CUDA_VISIBLE_DEVICES"])
            job_worker.run_job(json.loads(Path(args[-1]).read_text()))
            if legacy_receipt:
                receipt = Path("receipt.json")
                value = json.loads(receipt.read_text())
                value.pop("cost")
                receipt.write_text(json.dumps(value))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(jobs, "run_process_group", spawn)
    result = backend.train(request, job_id="cost-test")
    if legacy_receipt:
        assert all(value is None for value in asdict(result.cost).values())
    else:
        rounds = {"sft": 1, "grpo": 2, "codapo": 3}[algorithm]
        assert asdict(result.cost) == {
            "wall_seconds": 2.5,
            "prompt_tokens": 6 * rounds,
            "completion_tokens": 6 * rounds,
            "model_calls": 3 * rounds,
            "tool_calls": None,
        }
        receipt = json.loads(Path(result.receipt_path).read_text())
        assert receipt["cost"] == asdict(result.cost)
        if algorithm == "sft":
            assert receipt["selection"]["selected_count"] == 1

    receipt = json.loads(Path(result.receipt_path).read_text())
    retained = {item["path"] for item in receipt["retained_files"]}
    assert ("native/ray-runtime.json" in retained) == (algorithm != "sft")
    if distributed:
        assert receipt["schema"] == "alphahebe.training-receipt.v3"
        retained = {item["path"] for item in receipt["retained_files"]}
        assert "native/distributed-workers.json" in retained
        assert ("native/ray-runtime.json" in retained) == (algorithm == "grpo")
    if algorithm == "codapo":
        receipt = json.loads(Path(result.receipt_path).read_text())
        assert len(receipt["training_data_digests"]) == 3
        retained = {item["path"] for item in receipt["retained_files"]}
        assert "native/sampling/step-2/capture-1/batch.json" in retained


def test_dependency_preflight_failure_does_not_start_sampling(tmp_path, monkeypatch):
    from alphahebe.backends.verl.runtime import job_worker, provenance

    request, backend = request_and_backend(tmp_path)
    output = tmp_path / "preflight-job"
    output.mkdir()
    monkeypatch.chdir(output)
    monkeypatch.setattr(job_worker, "verify_runtime", lambda: {})

    def broken_import(name):
        raise ImportError("FlashAttention built against a different Torch")

    monkeypatch.setattr(provenance, "import_module", broken_import)
    monkeypatch.setattr(
        job_worker.DianaTrainingSampler,
        "sample",
        lambda *a, **k: pytest.fail("sampling must not start with a broken trainer"),
    )
    with pytest.raises(RuntimeError, match="before sampling"):
        job_worker.run_job(
            {
                "schema": "alphahebe.training-job.v2",
                "job_id": "preflight-test",
                "request": asdict(request),
                "training_envelope": asdict(backend.envelope),
                "output_dir": str(output),
                "harness": asdict(backend.harness),
            }
        )
    assert not list(output.iterdir())


def test_recipe_compatibility_preflight_never_starts_a_job(tmp_path, monkeypatch):
    request, backend = request_and_backend(tmp_path)
    monkeypatch.setattr(
        jobs.subprocess, "Popen", lambda *a, **k: pytest.fail("Unexpected dispatch")
    )
    backend.validate_request(request)
    incompatible = replace(request, algorithm="grpo", data_selection=None)
    with pytest.raises(ValueError, match="supported native-token"):
        backend.validate_request(incompatible)
    assert not backend.root.exists()


@pytest.mark.parametrize("harness_name", ["hebe_opencode", "hebe_pi", "hebe_deepseek"])
def test_grpo_native_harness_preflight_never_starts_a_job(tmp_path, monkeypatch, harness_name):
    request, backend = request_and_backend(tmp_path)
    request = replace(request, algorithm="grpo", data_selection=None)
    backend.harness = ModelHarnessConfig(harness_name)
    monkeypatch.setattr(
        jobs.subprocess, "Popen", lambda *a, **k: pytest.fail("Unexpected dispatch")
    )
    backend.validate_request(request)
    assert not backend.root.exists()

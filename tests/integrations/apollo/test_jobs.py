"""Real process timeout/exit tests; no simulated training success is claimed."""

import json
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.apollo import jobs
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.search.model.sampling import SamplingPlan, TokenTurn, TrainingBatch, TrainingSample
from alphahebe.search.model.selection import SFTSelection
from alphahebe.search.model.training import ModelTrainingRequest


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
    backend = jobs.ApolloTrainingBackend(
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


def test_grpo_container_cleanup_survives_process_cleanup_error(tmp_path, monkeypatch):
    from alphahebe.integrations.diana import opencode_worker

    request, backend = request_and_backend(tmp_path)
    request = replace(request, algorithm="grpo", data_selection=None)
    backend.harness = ModelHarnessConfig("hebe_opencode")
    cleaned = []
    monkeypatch.setattr(opencode_worker, "cleanup_worker", cleaned.append)

    def spawn(*args, **kwargs):
        directory = kwargs["cwd"] / "native" / "sampling" / "step-1"
        directory.mkdir(parents=True)
        (directory / "opencode-worker.json").write_text('{"pid":123}')
        return SimpleNamespace(pid=123, wait=lambda **k: 0, poll=lambda: 0)

    def denied(*args):
        raise PermissionError("process cleanup denied")

    monkeypatch.setattr(jobs.subprocess, "Popen", spawn)
    monkeypatch.setattr(jobs.os, "killpg", denied)
    with pytest.raises(PermissionError, match="cleanup denied"):
        backend.train(request, job_id="cleanup-failure")
    assert cleaned == [backend.root / "cleanup-failure" / "native" / "sampling" / "step-1"]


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
    from alphahebe.integrations.apollo import job_worker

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

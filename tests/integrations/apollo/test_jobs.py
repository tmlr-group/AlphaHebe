"""Real process timeout/exit tests; no simulated training success is claimed."""

import subprocess
import sys
import time
from pathlib import Path

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.apollo import jobs
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.search.model.sampling import SamplingPlan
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
    request = ModelTrainingRequest("sft", model, plan, 1, 0.001, 2, 64)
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
        sys.executable, tmp_path / "jobs", envelope, gpu="0", timeout_seconds=1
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

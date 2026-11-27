"""Mock native training through the public backend and real private job process.

Sampling, GPU/ABI preflight and native updates are explicit test doubles. JSON
transport, isolation, selection, token masks, hashes, costs, receipt generation,
checkpoint loading and parent-side validation use their actual implementations.
No GPU, optimizer, provider, benchmark or numerical quality check runs here.
"""

# ruff: noqa: E402 -- Optional CPU dependencies precede dependent imports.

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import pytest

if find_spec("verl") is None:
    pytest.skip(
        "Mock native fit/configuration requires optional verl (Python 3.10-3.12)",
        allow_module_level=True,
    )

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from safetensors.torch import load_file

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime import jobs
from alphahebe.integrations.bindings.huggingface import load_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TrainingBatch
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection
from examples.model_opt_methods.verify_sampling import create_tiny_checkpoint

pytestmark = pytest.mark.skipif(os.name != "posix", reason="real POSIX child isolation")
SOURCE = Path(__file__).resolve().parents[3]
DRIVER = Path(__file__).with_name("fixtures") / "mock_job_runtime.py"


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    assert Path(jobs.__file__).resolve().is_relative_to(SOURCE)
    with torch.random.fork_rng(devices=[]):
        return create_tiny_checkpoint(
            tmp_path_factory.mktemp("mock-job-model") / "baseline",
            hidden_size=8,
            num_attention_heads=2,
        )


def _request_and_backend(tmp_path, checkpoint, algorithm, scenario="normal", *, timeout=30):
    launcher = tmp_path / "test-python"
    launcher.write_text(
        "#!/bin/sh\nexec "
        + " ".join(
            shlex.quote(str(value)) for value in (sys.executable, "-u", DRIVER, SOURCE, scenario)
        )
        + ' "$@"\n'
    )
    launcher.chmod(0o700)
    plan = SamplingPlan("mock-round", checkpoint.policy, ("train",), 2, 4, 0.9, 7)
    request = ModelTrainingRequest(
        algorithm,
        checkpoint,
        plan,
        total_steps=2,
        learning_rate=0.001,
        micro_batch_size=1,
        max_prompt_tokens=16,
        data_selection=SFTSelection("success_only") if algorithm == "sft" else None,
    )
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "train", "problem": "public", "answer": "private-fixture"}]
            },
        }
    )
    backend = jobs.VerlTrainingBackend(
        launcher,
        tmp_path / "jobs",
        envelope,
        gpu="2,4",
        timeout_seconds=timeout,
        harness=ModelHarnessConfig("hebe_local_model") if algorithm == "sft" else None,
        allocator_strategy="expandable_segments",
    )
    return request, backend


def _child_observations(output):
    observed = json.loads((output / "mock-child.json").read_text())
    assert observed["mock_only"] is True
    assert (
        Path(observed["worker_source"])
        == (SOURCE / "alphahebe/backends/verl/runtime/job_worker.py").resolve()
    )
    assert observed["cwd"] == str(output)
    assert observed["cuda_visible_devices"] == "2,4"
    assert observed["offline"] == ["1", "1"]
    assert observed["allocator"] == "expandable_segments:True"
    assert observed["unexpected_environment"] == []


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_real_child_worker_returns_content_bound_mock_updates(
    tmp_path, checkpoint, monkeypatch, algorithm
):
    monkeypatch.setenv("PRIVATE_TOKEN", "test-secret-must-not-reach-child")
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key-must-not-reach-child")
    monkeypatch.setenv("PYTHONPATH", "/test-path-must-not-be-forwarded")
    request, backend = _request_and_backend(tmp_path, checkpoint, algorithm)
    result = backend.train(request, job_id="complete")
    output = backend.root / "complete"
    _child_observations(output)
    result.verify(request)
    checkpoint.verify()
    assert result.provenance["runtime"] == {
        "commits": {},
        "test_validation": {"mode": "mock", "source_admission": False},
    }
    assert result.checkpoints[-1].step == 2
    assert result.cost.wall_seconds > 0
    receipt = json.loads(Path(result.receipt_path).read_text())
    assert receipt["request_digest"] == request.digest
    assert receipt["status"] == "complete"
    assert receipt["harness_digest"] == (backend.harness.digest if backend.harness else None)
    assert all(item.path for item in result.retained_files)
    updates = json.loads((output / "native/mock-updates.json").read_text())
    assert len(updates) == 2
    assert updates[0]["parent"] == asdict(checkpoint.policy)
    assert updates[1]["parent"] == updates[0]["policy"]
    assert (
        len({checkpoint.policy.weights_digest, *[x["policy"]["weights_digest"] for x in updates]})
        == 3
    )
    assert result.checkpoints[-1].checkpoint.policy != checkpoint.policy
    model, tokenizer = load_checkpoint(result.checkpoints[-1].checkpoint, device="cpu")
    assert next(model.parameters()).device.type == "cpu"
    assert len(tokenizer) == 10
    base_weights = load_file(Path(checkpoint.directory) / "model.safetensors")
    final_weights = load_file(
        Path(result.checkpoints[-1].checkpoint.directory) / "model.safetensors"
    )
    second_update = load_file(output / "native/models/step-2/model.safetensors")
    assert base_weights.keys() == final_weights.keys() == second_update.keys()
    assert any(not torch.equal(base_weights[name], final_weights[name]) for name in base_weights)
    assert all(torch.equal(final_weights[name], second_update[name]) for name in final_weights)

    if algorithm == "sft":
        observation = json.loads((output / "mock-child.json").read_text())
        assert observation["bounded_sft_entry"] and observation["rank_zero_only_mock"]
        native_result = json.loads((output / "native/result.json").read_text())
        assert all(record["data"]["mock_only"] for record in native_result["metrics"])
        selected = SFTDataset.from_dict(json.loads((output / "batch.json").read_text()))
        assert len(selected.source.samples) == 2
        assert len(selected.samples) == 1
        assert selected.manifest["selected_turn_count"] == 2
        assert [entry["accepted"] for entry in selected.decisions] == [False, True]
        rows = json.loads((output / "native/mock-supervision.json").read_text())
        assert rows[0]["loss_mask"] == [0, 0, 1, 1]
        assert rows[1]["loss_mask"] == [0, 0, 0, 0, 0, 1, 0]
        assert (
            result.cost.prompt_tokens,
            result.cost.completion_tokens,
            result.cost.model_calls,
        ) == (8, 5, 3)
        assert receipt["selection"]["selected_count"] == 1
    else:
        assert (
            result.checkpoints[-1].checkpoint.policy.weights_digest
            == updates[-1]["policy"]["weights_digest"]
        )
        assert [item.step for item in result.checkpoints] == [1, 2]
        for step, previous_policy in (
            (1, checkpoint.policy),
            (2, result.checkpoints[0].checkpoint.policy),
        ):
            batch = TrainingBatch.from_dict(
                json.loads((output / f"native/sampling/step-{step}/batch.json").read_text())
            )
            assert batch.plan.policy == previous_policy
            assert all(len(sample.turns) == 1 for sample in batch.samples)
            batch.validate_for("grpo")
        assert (
            result.cost.prompt_tokens,
            result.cost.completion_tokens,
            result.cost.model_calls,
        ) == (8, 8, 4)


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
@pytest.mark.parametrize("scenario", ["fail-before", "fail-mid"])
def test_native_mock_failure_never_creates_a_success_receipt(
    tmp_path, checkpoint, algorithm, scenario
):
    request, backend = _request_and_backend(tmp_path, checkpoint, algorithm, scenario)
    with pytest.raises(RuntimeError, match="training job failed"):
        backend.train(request, job_id="failed")
    output = backend.root / "failed"
    _child_observations(output)
    assert not (output / "receipt.json").exists()
    assert not (output / "native/result.json").exists()
    checkpoint.verify()
    if scenario == "fail-mid":
        partial = ModelCheckpoint.from_dict(
            json.loads((output / "native/models/step-1.json").read_text())
        )
        partial.verify()
        assert partial.policy != checkpoint.policy
        assert not (output / "native/models/step-2.json").exists()


@pytest.mark.parametrize(
    "scenario,match",
    [
        ("tamper-receipt", "identity/status mismatch"),
        ("tamper-retained", "retained training file differs"),
        ("tamper-checkpoint", "checkpoint contents differ"),
    ],
)
def test_public_backend_rejects_post_worker_receipt_or_artifact_tampering(
    tmp_path, checkpoint, scenario, match
):
    request, backend = _request_and_backend(tmp_path, checkpoint, "sft", scenario)
    with pytest.raises(ValueError, match=match):
        backend.train(request, job_id="tampered")
    output = backend.root / "tampered"
    assert (output / "receipt.json").exists()
    _child_observations(output)
    checkpoint.verify()


def test_real_worker_timeout_retains_partial_data_without_success(tmp_path, checkpoint):
    request, backend = _request_and_backend(tmp_path, checkpoint, "sft", "timeout", timeout=10)
    with pytest.raises(subprocess.TimeoutExpired):
        backend.train(request, job_id="timeout")
    output = backend.root / "timeout"
    _child_observations(output)
    assert (output / "selection.json").is_file()
    assert (output / "native/resolved-config.yaml").is_file()
    assert not (output / "receipt.json").exists()
    assert not (output / "native/result.json").exists()
    pid = json.loads((output / "process.json").read_text())["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_real_worker_refuses_unowned_source_before_sampling_or_native_dispatch(
    tmp_path, checkpoint
):
    request, backend = _request_and_backend(tmp_path, checkpoint, "sft", "unverified-source")
    with pytest.raises(RuntimeError, match="training job failed"):
        backend.train(request, job_id="unverified")
    output = backend.root / "unverified"
    _child_observations(output)
    assert "verl must load from its pinned Git checkout" in (output / "job.log").read_text()
    assert not (output / "selection.json").exists()
    assert not (output / "source-batch.json").exists()
    assert not (output / "native").exists()
    assert not (output / "receipt.json").exists()
    pid = json.loads((output / "process.json").read_text())["pid"]
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)

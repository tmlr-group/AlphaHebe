"""Test-only child runtime: real job worker with mocked sampling/native updates.

No optimizer, Ray cluster, GPU, provider or benchmark executes. Each mock update
changes actual CPU safetensors and captures a new durable checkpoint. This
exercises orchestration and evidence contracts, not numerical training quality.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace


def main():
    source = Path(sys.argv[1]).resolve()
    scenario = sys.argv[2]
    assert sys.argv[3:5] == ["-m", "alphahebe.backends.verl.runtime.job_worker"]
    job_path = Path(sys.argv[5])
    sys.path.insert(0, str(source))

    from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
    from alphahebe.backends.verl.offline import off_policy, sft
    from alphahebe.backends.verl.on_policy import grpo
    from alphahebe.backends.verl.runtime import job_worker
    from alphahebe.integrations.bindings.huggingface import capture_checkpoint
    from alphahebe.integrations.diana.runtime.artifacts import (
        DianaAgentConfigCodec,
        canonical_bytes,
    )
    from alphahebe.optimization.lifecycle.contracts.sampling import (
        SamplingPlan,
        TokenTurn,
        TrainingBatch,
        TrainingSample,
    )
    from alphahebe.optimization.methods.model.sft.selection import SFTDataset

    assert Path(job_worker.__file__).resolve().is_relative_to(source)
    signal.signal(signal.SIGTERM, job_worker._cancel)
    body = json.loads(job_path.read_text())
    output = Path(body["output_dir"])
    native = output / "native"
    observations = {
        "mock_only": True,
        "worker_source": str(Path(job_worker.__file__).resolve()),
        "cwd": str(Path.cwd()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "offline": [os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")],
        "allocator": os.environ.get("PYTORCH_ALLOC_CONF"),
        "unexpected_environment": [
            key for key in ("PRIVATE_TOKEN", "OPENAI_API_KEY", "PYTHONPATH") if key in os.environ
        ],
    }
    assert not observations["unexpected_environment"]
    assert Path.cwd() == output and job_path.parent == output
    (output / "mock-child.json").write_bytes(canonical_bytes(observations))

    def sample(plan, algorithm):
        first = TokenTurn((1, 3), (4, 2), (1, 1), (-0.1, -0.2))
        second = TokenTurn(
            (1, 3, 4, 2, 5),
            (6, 2),
            (1, 0) if algorithm == "sft" else (1, 1),
            (-0.3, -0.4),
        )
        samples = []
        for task in plan.task_ids:
            for index in range(plan.group_size):
                if algorithm == "grpo":
                    # harness=None selects the actual collector's single-call
                    # path; multi-turn GRPO requires an explicit native harness.
                    turns = (first,)
                elif index == 0:
                    turns = (TokenTurn((1,), (7,), (1,), (-0.5,)),)
                else:
                    turns = (first, second)
                samples.append(
                    TrainingSample(
                        plan.round_id, task, index, plan.policy, turns, float(index), index > 0
                    )
                )
        batch = TrainingBatch(plan, tuple(samples))
        batch.validate_for(algorithm)
        return batch

    class Sampler:
        def __init__(self, root, envelope):
            self.envelope = envelope

        def sample(self, material, plan, *, algorithm):
            value = DianaAgentConfigCodec().load(material)
            bound = ModelCheckpoint.from_dict(value["config"]["checkpoint"])
            assert bound.policy == plan.policy and value["config"]["device"] == "cuda"
            return sample(plan, algorithm)

    if scenario == "unverified-source":
        # Exercise the real private-worker guard with an actual unowned package
        # before any sampling/native mocks can run, independent of host installs.
        from alphahebe.backends.verl.runtime import provenance

        unowned = output / "unowned" / "verl" / "__init__.py"
        unowned.parent.mkdir(parents=True)
        unowned.write_text("")
        provenance.importlib.util.find_spec = lambda name: SimpleNamespace(origin=str(unowned))
        job_worker.run_job(body)
        raise AssertionError("unowned source reached the mock worker")

    runtime = {
        "commits": {},
        "test_validation": {"mode": "mock", "source_admission": False},
    }
    # This child verifies real transport/receipts and synthetic CPU updates.
    # Installed wheel bytes cannot satisfy the production clean-Git guard.
    job_worker.verify_runtime = lambda: runtime
    sft.verify_runtime = lambda: runtime
    updates = []

    import torch

    def forbid_cuda(*args, **kwargs):
        raise AssertionError("mock job attempted to initialize CUDA")

    torch.cuda._lazy_init = forbid_cuda

    def update(checkpoint, step):
        from safetensors.torch import load_file, save_file

        destination = native / "models" / f"step-{step}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(checkpoint.verify(), destination)
        path = destination / "model.safetensors"
        tensors = load_file(path, device="cpu")
        name = next(key for key in sorted(tensors) if tensors[key].is_floating_point())
        tensors[name] = tensors[name] + torch.full_like(tensors[name], 0.01, device="cpu")
        save_file(tensors, path, metadata={"format": "pt", "mock_update": "true"})
        result = capture_checkpoint(destination)
        assert result.policy.weights_digest != checkpoint.policy.weights_digest
        assert result.policy.tokenizer_digest == checkpoint.policy.tokenizer_digest
        assert result.policy.chat_template_digest == checkpoint.policy.chat_template_digest
        (destination.parent / f"step-{step}.json").write_bytes(canonical_bytes(asdict(result)))
        updates.append(
            {"step": step, "parent": asdict(checkpoint.policy), "policy": asdict(result.policy)}
        )
        (native / "mock-updates.json").write_bytes(canonical_bytes(updates))
        return result

    def initialize(request):
        native.mkdir(parents=True)
        (native / "request.json").write_bytes(canonical_bytes(request))
        (native / "resolved-config.yaml").write_text("mock_only: true\noptimizer_executed: false\n")
        if scenario == "timeout":
            time.sleep(30)
        if scenario == "fail-before":
            raise RuntimeError("mock native updater failed before any update")

    def complete(request, algorithm, checkpoint, rounds=None):
        result = {
            "mock_only": True,
            "status": "complete",
            "algorithm": algorithm,
            "completed_steps": request["total_steps"],
            "parent_policy": asdict(ModelCheckpoint.from_dict(request["checkpoint"]).policy),
            "checkpoint": asdict(checkpoint),
            "runtime": runtime,
        }
        if rounds is not None:
            result["rounds"] = rounds
        (native / "result.json").write_bytes(canonical_bytes(result))
        return result

    def mock_native_sft(config):
        """Substitute compute below the real bounded SFT entry.

        The finite metrics are labeled synthetic protocol fixtures, not measured
        loss/gradients or optimizer-convergence evidence.
        """
        request = json.loads((native / "request.json").read_text())
        payload = Path(request["batch_path"]).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == request["batch_sha256"]
        selected = SFTDataset.from_dict(json.loads(payload))
        assert config.model.path == request["checkpoint"]["directory"]
        assert config.trainer.total_training_steps == request["total_steps"]
        assert config.data.custom_cls.path == "pkg://alphahebe.backends.verl.offline.sft_dataset"
        assert config.data.truncation == "error"
        assert config.data.train_batch_size == 2 and config.data.micro_batch_size_per_gpu == 1
        if scenario == "timeout":
            time.sleep(30)
        if scenario == "fail-before":
            raise RuntimeError("mock native updater failed before any update")
        from transformers import AutoTokenizer

        from alphahebe.backends.verl.offline.sft_dataset import NativeTokenDataset

        checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint.directory, local_files_only=True, trust_remote_code=False
        )
        rows = NativeTokenDataset(config.data.train_files, tokenizer, config.data)
        assert len(rows) == sum(len(item.turns) for item in selected.samples)
        (native / "mock-supervision.json").write_bytes(
            canonical_bytes(
                [
                    {key: value.tolist() for key, value in rows[index].items()}
                    for index in range(len(rows))
                ]
            )
        )
        metrics = Path(os.environ["VERL_FILE_LOGGER_PATH"])
        for step in range(1, request["total_steps"] + 1):
            checkpoint = update(checkpoint, step)
            with metrics.open("a") as target:
                target.write(
                    json.dumps(
                        {
                            "step": step,
                            "data": {
                                "mock_only": True,
                                "train/loss": 0.0,
                                "train/grad_norm": 0.0,
                                "train/lr": config.optim.lr,
                            },
                        }
                    )
                    + "\n"
                )
            if scenario == "fail-mid":
                raise RuntimeError("mock native updater failed after its first update")
        destination = (
            Path(config.trainer.default_local_dir)
            / f"global_step_{request['total_steps']}"
            / "huggingface"
        )
        destination.parent.mkdir(parents=True)
        shutil.copytree(checkpoint.verify(), destination)

    def mock_torchrun(argv, *, check):
        assert check is True
        assert argv[1:4] == ["-m", "torch.distributed.run", "--standalone"]
        count = len(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
        assert argv[4:7] == [
            f"--nproc-per-node={count}",
            "-m",
            "alphahebe.backends.verl.offline.sft",
        ]
        request = json.loads(Path(argv[7]).read_text())
        rank_environment = {
            "RANK": "0",
            "WORLD_SIZE": str(count),
            "TORCHELASTIC_RUN_ID": "mock-rank-zero-only",
        }
        original = {key: os.environ.get(key) for key in rank_environment}
        logger_before = os.environ.get("VERL_FILE_LOGGER_PATH")
        os.environ.update(rank_environment)
        try:
            sft.run_request(request)
        finally:
            for key, value in original.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            assert os.environ.get("VERL_FILE_LOGGER_PATH") == logger_before
        observations["bounded_sft_entry"] = True
        observations["rank_zero_only_mock"] = True
        (output / "mock-child.json").write_bytes(canonical_bytes(observations))
        return SimpleNamespace(returncode=0)

    def mock_grpo(request):
        initialize(request)
        (native / "ray-runtime.json").write_text('{"mock_only":true,"ray_started":false}')
        checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
        plan_value = dict(request["sampling_plan"])
        plan_value["policy"] = PolicyIdentity(**plan_value["policy"])
        plan = SamplingPlan(**plan_value)
        rounds = []
        for step in range(1, request["total_steps"] + 1):
            import numpy as np

            current = replace(plan, round_id=f"{plan.round_id}-{step}", policy=checkpoint.policy)
            batch = sample(current, "grpo")
            directory = native / "sampling" / f"step-{step}"
            directory.mkdir(parents=True)
            content = canonical_bytes(batch.to_dict())
            (directory / "batch.json").write_bytes(content)
            (directory / "identity.json").write_bytes(
                canonical_bytes({"mock_only": True, "policy": asdict(checkpoint.policy)})
            )
            np.savez(native / f"numeric-step-{step}.npz", mock_only=np.array(True))
            rounds.append({"step": step, "batch_sha256": hashlib.sha256(content).hexdigest()})
            checkpoint = update(checkpoint, step)
            if scenario == "fail-mid":
                raise RuntimeError("mock native updater failed after its first update")
        (native / "rounds.json").write_bytes(canonical_bytes(rounds))
        return complete(request, "grpo", checkpoint, rounds)

    job_worker.preflight_training = lambda algorithm, **kwargs: None
    sft.preflight_training = lambda algorithm, **kwargs: None
    job_worker.DianaTrainingSampler = Sampler
    # Keep the real subprocess module intact. Only the worker's native torchrun
    # dispatch is replaced inside this explicitly admitted mock child.
    job_worker.subprocess = SimpleNamespace(run=mock_torchrun)
    off_policy.main_entry = mock_native_sft
    grpo.run_request = mock_grpo
    job_worker.run_job(body)

    receipt_path = output / "receipt.json"
    if scenario == "tamper-receipt":
        receipt = json.loads(receipt_path.read_text())
        receipt["request_digest"] = "0" * 64
        receipt_path.write_bytes(canonical_bytes(receipt))
    elif scenario == "tamper-retained":
        with (native / "resolved-config.yaml").open("a") as target:
            target.write("tampered_after_worker: true\n")
    elif scenario == "tamper-checkpoint":
        receipt = json.loads(receipt_path.read_text())
        checkpoint = ModelCheckpoint.from_dict(receipt["checkpoints"][-1]["checkpoint"])
        path = Path(checkpoint.directory) / "model.safetensors"
        content = bytearray(path.read_bytes())
        content[-1] ^= 1
        path.write_bytes(content)


if __name__ == "__main__":
    main()

"""Bounded SFT entry that delegates updates to the pinned native trainer.

Launch with torchrun (one process per selected GPU), not a replacement
local loss implementation:
    torchrun --standalone --nproc-per-node=N -m alphahebe.backends.verl.offline.sft request.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.checkpoints.export_precision import preserve_export_precision
from alphahebe.backends.verl.checkpoints.lora_export import export_lora_checkpoint
from alphahebe.backends.verl.runtime.provenance import preflight_training, verify_runtime
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, resolve_checkpoint
from alphahebe.optimization.methods.model.sft.selection import SFTDataset


def _prepare_output(output, request, rank, launch_id):
    """Rank zero owns creation; siblings join only this exact torchrun launch."""
    marker = output / "launch.json"
    expected = {"launch_id": launch_id, "request_digest": digest(request)}
    if rank == 0:
        if output.is_symlink() or (output.exists() and any(output.iterdir())):
            raise ValueError("output_dir must be a new or empty directory")
        output.mkdir(parents=True, exist_ok=True, mode=0o700)
        write_json(marker, expected)
    else:
        deadline = time.monotonic() + 30
        while not marker.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("SFT rank zero did not initialize this output directory")
            time.sleep(0.05)
        if json.loads(marker.read_text()) != expected:
            raise ValueError("SFT output belongs to a different launch or request")


def run_request(request: dict, *, distributed=None) -> dict:
    required = {
        "checkpoint",
        "batch_path",
        "batch_sha256",
        "output_dir",
        "total_steps",
        "learning_rate",
        "batch_size",
        "micro_batch_size",
        "max_sequence_length",
        "seed",
        "lora",
    }
    if set(request) != required:
        raise ValueError("SFT request fields differ from the supported contract")
    for key in ("total_steps", "batch_size", "micro_batch_size", "max_sequence_length", "seed"):
        minimum = 0 if key == "seed" else 1
        if type(request[key]) is not int or request[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    lr = request["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be positive and finite")
    lora = request["lora"]
    if lora is not None and (
        not isinstance(lora, list)
        or len(lora) != 2
        or any(type(value) is not int or value < 1 for value in lora)
    ):
        raise ValueError("lora must be null or a [rank, alpha] pair of positive integers")
    if "WORLD_SIZE" not in os.environ or "RANK" not in os.environ:
        raise RuntimeError("this SFT adapter must be launched through torchrun")
    try:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except ValueError as error:
        raise RuntimeError("torchrun must set valid RANK and WORLD_SIZE") from error
    launch_id = os.environ.get("TORCHELASTIC_RUN_ID")
    if world_size < 1 or not 0 <= rank < world_size or not launch_id or launch_id == "none":
        raise RuntimeError("SFT requires a unique torchrun rendezvous id and valid rank/world size")
    if request["batch_size"] % (request["micro_batch_size"] * world_size):
        raise ValueError("SFT batch size must divide into complete per-GPU microbatches")
    runtime = verify_runtime()
    preflight_training("sft", lora=lora is not None)
    if distributed is not None:
        from alphahebe.backends.verl.runtime.distributed import DistributedTraining

        if not isinstance(distributed, DistributedTraining):
            raise TypeError("distributed must be a DistributedTraining topology")
        distributed.validate_algorithm("sft")
        distributed.validate_path(request["checkpoint"]["directory"])
        distributed.validate_path(request["batch_path"])
        distributed.validate_path(request["output_dir"])
    checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
    model_path = resolve_checkpoint(checkpoint)
    data_path = Path(request["batch_path"])
    if not data_path.is_absolute() or data_path.is_symlink() or not data_path.is_file():
        raise ValueError("batch_path must be an absolute regular file")
    content = data_path.read_bytes()
    if hashlib.sha256(content).hexdigest() != request["batch_sha256"]:
        raise ValueError("training data differs from the authorized batch digest")
    batch = SFTDataset.from_dict(json.loads(content))
    if batch.source.plan.policy != checkpoint.policy:
        raise ValueError("first-version SFT requires samples from the bound base policy")
    rows = sum(len(sample.turns) for sample in batch.samples)
    batch_size = request["batch_size"]
    if rows % batch_size or batch_size % request["micro_batch_size"]:
        raise ValueError("SFT row/batch/microbatch sizes must divide without dropping samples")
    if any(
        len(turn.prompt_token_ids) + len(turn.response_token_ids) > request["max_sequence_length"]
        for sample in batch.samples
        for turn in sample.turns
    ):
        raise ValueError("SFT sequence exceeds maximum length; truncation is forbidden")
    output = Path(request["output_dir"])
    if not output.is_absolute():
        raise ValueError("output_dir must be an absolute directory")
    if output.resolve().is_relative_to(model_path.resolve()):
        raise ValueError("training output must not modify the baseline checkpoint bundle")
    _prepare_output(output, request, rank, launch_id)
    if distributed is not None:
        from alphahebe.backends.verl.runtime.distributed import attest_sft_ranks

        runtime["distributed"] = attest_sft_ranks(
            distributed, output, request, runtime.copy(), launch_id
        )

    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf

    from alphahebe.backends.verl.offline.off_policy import main_entry

    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="sft")
    # Every torchrun rank trains (verl's DDP path). Shared outputs are
    # written by rank 0 only; per-rank copies avoid write races for inputs
    # each rank's dataset hook reads.
    batch_copy = output / f"batch.rank{rank}.json"
    metrics_path = output / f"native-metrics.rank{rank}.jsonl"
    overrides = {
        "model.path": str(model_path),
        "model.use_remove_padding": False,
        "model.enable_gradient_checkpointing": False,
        "model.trust_remote_code": False,
        "data.train_files": str(batch_copy),
        "data.val_files": None,
        "data.custom_cls.path": "pkg://alphahebe.backends.verl.offline.sft_dataset",
        "data.custom_cls.name": "NativeTokenDataset",
        "data.num_workers": 0,
        "data.train_batch_size": batch_size,
        "data.micro_batch_size_per_gpu": request["micro_batch_size"],
        "data.use_dynamic_bsz": False,
        "data.pad_mode": "no_padding",
        "data.truncation": "error",
        "data.max_length": request["max_sequence_length"],
        "optim.lr": lr,
        "optim.weight_decay": 0.0,
        "engine.use_torch_compile": False,
        "engine.seed": request["seed"],
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.total_training_steps": request["total_steps"],
        "trainer.total_epochs": math.ceil(request["total_steps"] / (rows // batch_size)),
        "trainer.resume_mode": "disable",
        "trainer.save_freq": request["total_steps"],
        "trainer.test_freq": -1,
        "trainer.logger": ["console", "file"],
        "trainer.project_name": "alphahebe-model-learning",
        "trainer.experiment_name": "sft",
        "trainer.seed": request["seed"],
        "checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
    }
    if distributed is not None:
        overrides["trainer.nnodes"] = len(distributed.nodes)
        overrides["trainer.n_gpus_per_node"] = distributed.gpus_per_node
    if lora is not None:
        # Keep the native FP32 model initialization: lowering it also rounds
        # Qwen's nonpersistent RoPE buffers before mixed precision can protect
        # them. FSDP still uses BF16 computation with FP32 buffers by default.
        # Gradient checkpointing bounds activation memory for the frozen trunk.
        overrides["model.lora_rank"] = lora[0]
        overrides["model.lora_alpha"] = lora[1]
        overrides["engine.model_dtype"] = "float32"
        overrides["model.enable_gradient_checkpointing"] = True
        # Only the merged full-weight export is consumed downstream; skipping
        # FSDP shards and optimizer state keeps the checkpoint footprint at
        # one model copy.
        overrides["checkpoint.save_contents"] = ["hf_model"]
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=False)
    OmegaConf.resolve(config)
    # Each rank consumes its own private immutable copy of the authorized batch.
    batch_copy.write_bytes(content)
    if rank == 0:
        (output / "request.json").write_text(json.dumps(request, indent=2))
        (output / "resolved-config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    previous_logger_path = os.environ.get("VERL_FILE_LOGGER_PATH")
    os.environ["VERL_FILE_LOGGER_PATH"] = str(metrics_path)
    try:
        main_entry(config)
    finally:
        if previous_logger_path is None:
            os.environ.pop("VERL_FILE_LOGGER_PATH", None)
        else:
            os.environ["VERL_FILE_LOGGER_PATH"] = previous_logger_path
    if rank != 0:
        return None
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    if [record["step"] for record in metrics] != list(range(1, request["total_steps"] + 1)):
        raise RuntimeError("native SFT metrics do not establish all requested update steps")
    for record in metrics:
        for field in ("train/loss", "train/grad_norm", "train/lr"):
            value = record["data"].get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise RuntimeError(f"native SFT produced absent/nonfinite {field}")
    export_dir = output / "checkpoints" / f"global_step_{request['total_steps']}" / "huggingface"
    if lora is not None:
        export_dir = export_lora_checkpoint(
            checkpoint,
            export_dir,
            export_dir.with_name("huggingface-merged"),
            task_root=output,
            lora=lora,
        )
    else:
        destination = export_dir.with_name("huggingface-export")
        shutil.copytree(export_dir, destination)
        preserve_export_precision(destination)
        export_dir = destination
    checkpoint.resolve_directory()
    candidate = capture_checkpoint(export_dir)
    result = {
        "status": "complete",
        "algorithm": "sft",
        "runtime": runtime,
        "batch_sha256": request["batch_sha256"],
        "parent_policy": asdict(checkpoint.policy),
        "checkpoint": asdict(candidate),
        "completed_steps": request["total_steps"],
        "metrics": metrics,
        "training_resume_supported": False,
    }
    with (output / "result.json").open("x") as destination:
        json.dump(result, destination, indent=2, allow_nan=False)
    return result


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    if len(sys.argv) == 2:
        run_request(request)
    else:
        from alphahebe.backends.verl.runtime.distributed import DistributedTraining

        topology = DistributedTraining.from_dict(json.loads(Path(sys.argv[2]).read_text()))
        run_request(request, distributed=topology)


if __name__ == "__main__":
    main()

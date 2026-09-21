"""Bounded SFT entry that delegates updates to Apollo's native trainer.

Launch with torchrun (one process per selected GPU), not a replacement
local loss implementation:
    torchrun --standalone --nproc-per-node=N -m alphahebe.integrations.apollo.sft request.json
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.apollo.provenance import verify_runtime
from alphahebe.integrations.huggingface import capture_checkpoint, validate_checkpoint
from alphahebe.search.model.selection import SFTDataset


def run_request(request: dict) -> dict:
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
    except ValueError as error:
        raise RuntimeError("torchrun must set RANK to this process's index") from error
    runtime = verify_runtime()
    checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
    model_path = validate_checkpoint(checkpoint)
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
    # Torn between ranks: every process checks this before the long trainer
    # imports, so a sibling may legitimately have created the (still empty)
    # directory meanwhile. Reject only directories with content; the "x"
    # create of result.json stays the real single-writer guarantee.
    if output.exists() and any(output.iterdir()):
        raise ValueError("output_dir must be a new or empty directory")
    if output.resolve().is_relative_to(model_path.resolve()):
        raise ValueError("training output must not modify the baseline checkpoint bundle")

    from alphaapollo.learning.off_policy.main_off_policy import main_entry
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_directory = (
        Path(runtime["origins"]["alphaapollo"]) / "alphaapollo/learning/off_policy/configs"
    )
    with initialize_config_dir(config_dir=str(config_directory), version_base=None):
        config = compose(config_name="sft_trainer_informal_math")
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
        "data.custom_cls.path": "pkg://alphahebe.integrations.apollo.sft_dataset",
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
    if lora is not None:
        # Freeze the base weights and train a low-rank adapter; the saved
        # hf_model merges the adapter back into full weights. The frozen base
        # stays in bf16 (fp32 doubles the sharding peak for weights that do
        # not train), and gradient checkpointing trades cheap recomputation
        # of the frozen trunk for the activation memory that MoE grouped
        # matrix multiplications otherwise peak on.
        overrides["model.lora_rank"] = lora[0]
        overrides["model.lora_alpha"] = lora[1]
        overrides["model.lora.merge"] = True
        overrides["engine.model_dtype"] = "bfloat16"
        overrides["model.enable_gradient_checkpointing"] = True
        # Only the merged full-weight export is consumed downstream; skipping
        # FSDP shards and optimizer state keeps the checkpoint footprint at
        # one model copy.
        overrides["checkpoint.save_contents"] = ["hf_model"]
    for key, value in overrides.items():
        OmegaConf.update(config, key, value, merge=False)
    OmegaConf.resolve(config)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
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
        export_dir = _merge_lora_export(model_path, export_dir, lora)
    checkpoint.verify()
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


_LORA_KEY_PREFIX = "base_model.model."


def _lora_adapter_name(key: str) -> str:
    return key.replace(_LORA_KEY_PREFIX, "")


def _merge_lora_export(model_path, export_dir, lora):
    """Rebuild the merged full-weight export the trainer should have written.

    verl's ``hf_model`` checkpoint saves the wrapped PEFT state dict as-is
    (``base_model.model.*``-prefixed keys with ``lora_A``/``lora_B`` entries)
    and never reads ``model.lora.merge`` on this path, so loading the export
    with plain transformers silently drops every trained update. Extract the
    adapter from that export, merge it into a fresh base copy on CPU, and
    replace the export directory with the merged full weights.
    """
    import shutil

    import torch
    import transformers
    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    rank, alpha = int(lora[0]), int(lora[1])
    adapters = {}
    for shard in sorted(Path(export_dir).glob("model-*.safetensors")):
        for key, value in load_file(str(shard)).items():
            if "lora_" in key:
                adapters[_lora_adapter_name(key)] = value
    if not adapters:
        raise RuntimeError("trainer export contains no LoRA adapter weights to merge")
    stage = Path(export_dir).parent / "adapter"
    stage.mkdir(parents=True, exist_ok=True)
    save_file(adapters, str(stage / "adapter_model.safetensors"))
    (stage / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": rank,
                "lora_alpha": alpha,
                "lora_dropout": 0.0,
                "target_modules": "all-linear",
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "base_model_name_or_path": str(model_path),
            }
        )
    )
    config = transformers.AutoConfig.from_pretrained(str(model_path))
    architecture = getattr(transformers, config.architectures[0])
    base = architecture.from_pretrained(str(model_path), torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, str(stage)).merge_and_unload()
    merged_dir = Path(export_dir).parent / "huggingface-merged"
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    for name in (
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
    ):
        source = Path(model_path) / name
        if source.is_file():
            (merged_dir / name).write_bytes(source.read_bytes())
    shutil.rmtree(Path(export_dir))
    shutil.rmtree(stage)
    merged_dir.rename(Path(export_dir))
    return Path(export_dir)


def main():
    request = json.loads(Path(sys.argv[1]).read_text())
    run_request(request)


if __name__ == "__main__":
    main()

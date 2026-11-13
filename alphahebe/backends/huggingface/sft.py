"""Bounded, single-device SFT over a frozen Hebe token dataset."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from alphacore.storage import read_bytes

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.model_opt_methods.sft.selection import SFTDataset

_MAX_MODEL_ELEMENTS = 50_000_000
_MAX_BATCH_BYTES = 16 * 1024 * 1024
_MAX_LORA_RANK = 64


def run_request(request: dict) -> dict:
    """Train on Apple Metal and publish one independently loadable checkpoint."""
    expected = {
        "checkpoint",
        "batch_path",
        "batch_sha256",
        "output_dir",
        "total_steps",
        "learning_rate",
        "max_sequence_length",
        "seed",
        "lora",
    }
    if set(request) != expected:
        raise ValueError("Apple Metal SFT request fields differ from the supported contract")
    for key, low, high in (
        ("total_steps", 1, 100),
        ("max_sequence_length", 2, 512),
        ("seed", 0, 2**32 - 1),
    ):
        if type(request[key]) is not int or not low <= request[key] <= high:
            raise ValueError(f"{key} must be an integer from {low} through {high}")
    lr = request["learning_rate"]
    if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be positive and finite")
    lora = request["lora"]
    if lora is not None and (
        not isinstance(lora, list)
        or len(lora) != 2
        or any(type(value) is not int or value < 1 for value in lora)
    ):
        raise ValueError("lora must be null or [rank, alpha] with positive integers")
    if lora is not None and lora[0] > _MAX_LORA_RANK:
        raise ValueError(f"Apple Metal SFT LoRA rank must be at most {_MAX_LORA_RANK}")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Apple Metal SFT requires native Apple Silicon macOS")

    checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
    baseline = checkpoint.verify()
    data = Path(request["batch_path"])
    if not data.is_absolute():
        raise ValueError("batch_path must be an absolute regular file")
    content = read_bytes(data.parent.resolve(), data.name, limit=_MAX_BATCH_BYTES)
    if hashlib.sha256(content).hexdigest() != request["batch_sha256"]:
        raise ValueError("training data differs from the authorized batch digest")
    dataset = SFTDataset.from_dict(json.loads(content))
    if dataset.source.plan.policy != checkpoint.policy:
        raise ValueError("SFT samples must match the bound base policy")
    output = Path(request["output_dir"])
    if not output.is_absolute() or output.resolve().is_relative_to(baseline.resolve()):
        raise ValueError("output_dir must be absolute and outside the baseline checkpoint")

    import torch
    import transformers
    from safetensors import safe_open

    from alphahebe.model_opt_methods.sft.token_dataset import NativeTokenDataset

    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch Metal device is unavailable")
    weight_files = [row for row in checkpoint.files if row.path.endswith(".safetensors")]
    if (
        len(weight_files) != 1
        or weight_files[0].path != "model.safetensors"
        or weight_files[0].size > 210_000_000
    ):
        raise ValueError("This profile requires one unsharded checkpoint up to 210 MB")
    weights_name = weight_files[0].path
    with safe_open(baseline / weights_name, framework="pt") as weights:
        if (
            sum(math.prod(weights.get_slice(name).get_shape()) for name in weights.keys())
            > _MAX_MODEL_ELEMENTS
        ):
            raise ValueError("This profile supports up to 50M checkpoint tensor elements")
    config = transformers.AutoConfig.from_pretrained(
        baseline, local_files_only=True, trust_remote_code=False
    )
    with torch.device("meta"):
        unallocated = transformers.AutoModelForCausalLM.from_config(
            config, trust_remote_code=False, attn_implementation="eager"
        )
    if sum(p.numel() for p in unallocated.parameters()) > _MAX_MODEL_ELEMENTS:
        raise ValueError("This profile requires one unsharded checkpoint up to 50M parameters")
    del unallocated
    torch.manual_seed(request["seed"])
    model, tokenizer = load_checkpoint(checkpoint)
    model = model.float().to("mps")
    if lora is not None:
        from peft import LoraConfig, TaskType, get_peft_model

        model = get_peft_model(
            model,
            LoraConfig(r=lora[0], lora_alpha=lora[1], task_type=TaskType.CAUSAL_LM),
        )
    model.train()
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    write_json(output / "request.json", request)
    frozen_data = output / "authorized-batch.json"
    frozen_data.write_bytes(content)
    rows = NativeTokenDataset(
        str(frozen_data),
        tokenizer,
        SimpleNamespace(
            pad_mode="no_padding", truncation="error", max_length=request["max_sequence_length"]
        ),
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=lr,
    )
    losses = []
    for step in range(request["total_steps"]):
        row = rows[step % len(rows)]
        tokens = row["input_ids"].unsqueeze(0).to("mps")
        labels = tokens.masked_fill(row["loss_mask"].unsqueeze(0).to("mps") == 0, -100)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=tokens, labels=labels, use_cache=False).loss
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError("Non-finite Apple Metal SFT loss")
        loss.backward()
        optimizer.step()
        losses.append(value)

    if lora is not None:
        model = model.merge_and_unload(safe_merge=True)
    candidate_dir = output / "checkpoint"
    model.save_pretrained(candidate_dir, safe_serialization=True)
    for name in set(checkpoint.tokenizer_files) | set(checkpoint.template_files):
        shutil.copyfile(baseline / name, candidate_dir / name)
    candidate = capture_checkpoint(candidate_dir)
    candidate.verify()
    checkpoint.verify()
    if candidate.tokenizer_files != checkpoint.tokenizer_files or (
        candidate.policy.tokenizer_digest != checkpoint.policy.tokenizer_digest
        or candidate.policy.chat_template_digest != checkpoint.policy.chat_template_digest
    ):
        raise RuntimeError("SFT changed the tokenizer or chat template identity")
    with (
        safe_open(baseline / weights_name, framework="pt") as before,
        safe_open(candidate_dir / weights_name, framework="pt") as after,
    ):
        if set(before.keys()) != set(after.keys()):
            raise RuntimeError("SFT changed the set of checkpoint tensors")
        changed = False
        for name in before.keys():
            original = before.get_tensor(name)
            updated = after.get_tensor(name)
            if original.shape != updated.shape or not torch.isfinite(updated).all():
                raise RuntimeError(f"Invalid SFT checkpoint tensor {name}")
            changed |= not torch.equal(original.to(updated.dtype), updated)
    if not changed:
        raise RuntimeError("SFT completed without a changed safetensors artifact")
    result = {
        "schema": "alphahebe.apple-metal-sft.v1",
        "checkpoint": asdict(candidate),
        "source_policy": asdict(checkpoint.policy),
        "batch_sha256": request["batch_sha256"],
        "request_digest": digest(request),
        "completed_steps": len(losses),
        "losses": losses,
        "runtime": {
            "device": "mps",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "macos": platform.mac_ver()[0],
        },
    }
    write_json(output / "result.json", result)
    return result

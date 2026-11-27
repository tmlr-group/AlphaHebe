"""Bounded, single-device SFT over a frozen Hebe token dataset."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import stat
import tempfile
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from alphacore.storage import FileLease, read_bytes, sync_directory

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, load_checkpoint
from alphahebe.optimization.methods.model.sft.selection import SFTDataset

_MAX_MODEL_ELEMENTS = 50_000_000
_MAX_BATCH_BYTES = 16 * 1024 * 1024
_MAX_LORA_RANK = 64
_MAX_STATE_BYTES = 1_200_000_000
_TRAINING_LOCK = Lock()


class MetalSFTCancelled(RuntimeError):
    """Training stopped at a completed step and can resume from the saved state."""


def run_request(
    request: dict,
    *,
    resume: bool = False,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Train on Apple Metal. Cooperative cancellation saves a resumable step."""
    if type(resume) is not bool:
        raise TypeError("resume must be boolean")
    if cancelled is not None and not callable(cancelled):
        raise TypeError("cancelled must be callable")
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
        or any(type(value) is not int or not 1 <= value <= 2**31 - 1 for value in lora)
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
    if (
        not output.is_absolute()
        or output.is_symlink()
        or output.resolve().is_relative_to(baseline.resolve())
    ):
        raise ValueError("output_dir must be absolute and outside the baseline checkpoint")

    output.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        output.mkdir(mode=0o700, exist_ok=False)
    with FileLease.acquire(output / ".training.lock"):
        if resume:
            saved_request = read_bytes(output, "request.json", limit=_MAX_BATCH_BYTES)
            if digest(json.loads(saved_request)) != digest(request):
                raise ValueError("resume request differs from the original run")
            frozen_data = read_bytes(output, "authorized-batch.json", limit=_MAX_BATCH_BYTES)
            if frozen_data != content:
                raise ValueError("resume batch differs from the original run")
            receipt = output / "result.json"
            pending = output / ".pending-result.json"
            candidate_dir = output / "checkpoint"
            if receipt.is_file() or candidate_dir.exists() or candidate_dir.is_symlink():
                source = receipt if receipt.is_file() else pending
                result = json.loads(read_bytes(output, source.name, limit=_MAX_BATCH_BYTES))
                candidate = ModelCheckpoint.from_dict(result["checkpoint"])
                if (
                    result["request_digest"] != digest(request)
                    or Path(candidate.directory) != candidate_dir
                ):
                    raise ValueError("published result is bound to a different request")
                candidate.verify()
                if source == pending:
                    os.replace(pending, receipt)
                    sync_directory(output)
                (output / "training-state.pt").unlink(missing_ok=True)
                return result
        with _TRAINING_LOCK:
            return _train(request, checkpoint, baseline, content, output, resume, cancelled)


def _save_progress(path, model, optimizer, losses, request_digest, torch):
    state = {
        "request_digest": request_digest,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "losses": losses,
        "cpu_rng": torch.get_rng_state(),
        "mps_rng": torch.mps.get_rng_state(),
    }
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".training-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            torch.save(state, stream)
            if stream.tell() > _MAX_STATE_BYTES:
                raise ValueError("training state exceeds the profile size limit")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _train(request, checkpoint, baseline, content, output, resume, cancelled):
    import torch
    import transformers
    from safetensors import safe_open

    from alphahebe.optimization.methods.model.sft.token_dataset import NativeTokenDataset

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
    lr, lora = request["learning_rate"], request["lora"]
    request_digest = digest(request)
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
    frozen_data = output / "authorized-batch.json"
    if not resume:
        write_json(output / "request.json", request)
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
    progress = output / "training-state.pt"
    losses = []
    if resume:
        try:
            descriptor = os.open(progress, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            raise ValueError("resume requires regular saved training state") from exc
        with os.fdopen(descriptor, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_STATE_BYTES:
                raise ValueError("invalid training state file")
            state = torch.load(stream, weights_only=True, map_location="cpu")
        losses = state["losses"]
        if (
            state["request_digest"] != request_digest
            or not isinstance(losses, list)
            or len(losses) > request["total_steps"]
            or any(type(value) is not float or not math.isfinite(value) for value in losses)
        ):
            raise ValueError("training state differs from the original run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.mps.set_rng_state(state["mps_rng"])
    for step in range(len(losses), request["total_steps"]):
        if cancelled is not None and cancelled():
            _save_progress(progress, model, optimizer, losses, request_digest, torch)
            raise MetalSFTCancelled(f"Apple Metal SFT cancelled after {len(losses)} steps")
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
    with tempfile.TemporaryDirectory(dir=output, prefix=".checkpoint-") as directory:
        staging = Path(directory)
        result = _publish(request, checkpoint, baseline, output, staging, model, losses)
    progress.unlink(missing_ok=True)
    return result


def _publish(request, checkpoint, baseline, output, candidate_dir, model, losses):
    import torch
    import transformers
    from safetensors import safe_open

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
        safe_open(baseline / "model.safetensors", framework="pt") as before,
        safe_open(candidate_dir / "model.safetensors", framework="pt") as after,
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
    destination = output / "checkpoint"
    candidate = replace(candidate, directory=str(destination))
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
    result = json.loads(json.dumps(result))
    pending = output / ".pending-result.json"
    write_json(pending, result)
    for row in candidate.files:
        with (candidate_dir / row.path).open("rb") as stream:
            os.fsync(stream.fileno())
    sync_directory(candidate_dir)
    os.replace(candidate_dir, destination)
    os.replace(pending, output / "result.json")
    sync_directory(output)
    return result

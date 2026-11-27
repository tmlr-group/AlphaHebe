"""Validate and merge a trainer's PEFT weights into a new full-model checkpoint.

The trainer export is retained unchanged, including when validation fails. Both
SFT and GRPO can use this boundary without importing each other's trainer code.
"""

from __future__ import annotations

import gc
import json
import re
import shutil
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.bindings.huggingface import capture_checkpoint, resolve_checkpoint

_ADAPTER_KEY = re.compile(r"(base_model\.model\..+\.lora_[AB])(?:\.default)?\.weight")


def export_lora_checkpoint(
    checkpoint: ModelCheckpoint,
    trainer_export: str | Path,
    destination: str | Path,
    *,
    task_root: str | Path,
    lora: tuple[int, int] | list[int],
) -> Path:
    checkpoint = publish_lora_checkpoint(
        checkpoint, trainer_export, destination, task_root=task_root, lora=lora
    )
    return Path(checkpoint.directory)


def publish_lora_checkpoint(
    checkpoint: ModelCheckpoint,
    trainer_export: str | Path,
    destination: str | Path,
    *,
    task_root: str | Path,
    lora: tuple[int, int] | list[int],
) -> ModelCheckpoint:
    """Export the supported all-linear, bias-free LoRA contract as plain weights.

    Only a new destination below the caller's task directory may be written.
    The caller owns that directory and must not publish a result until this
    function returns. A failed export is retained for diagnosis, not reused.
    """
    if (
        not isinstance(lora, (tuple, list))
        or len(lora) != 2
        or any(type(value) is not int or value < 1 for value in lora)
    ):
        raise ValueError("lora must be a positive (rank, alpha) pair")
    baseline = resolve_checkpoint(checkpoint)
    source, target = _export_paths(baseline, trainer_export, destination, task_root)
    adapters = _read_adapters(source)

    import transformers
    from peft import LoraConfig, get_peft_model

    config = transformers.AutoConfig.from_pretrained(
        baseline, local_files_only=True, trust_remote_code=False
    )
    architectures = config.architectures
    if not isinstance(architectures, list) or len(architectures) != 1:
        raise ValueError("LoRA export requires one explicit Transformers architecture")
    architecture = getattr(transformers, architectures[0], None)
    if not isinstance(architecture, type) or not issubclass(
        architecture, transformers.PreTrainedModel
    ):
        raise ValueError("LoRA export requires a built-in Transformers model architecture")
    base = _load_plain_model(architecture, baseline)
    native_keys = set(base.state_dict())
    model = get_peft_model(
        base,
        LoraConfig(
            r=lora[0],
            lora_alpha=lora[1],
            lora_dropout=0.0,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    _load_exact_adapters(model, adapters)
    del adapters
    merged = model.merge_and_unload(safe_merge=True)
    if set(merged.state_dict()) != native_keys:
        raise RuntimeError("LoRA merge did not restore the plain model's state keys")
    checkpoint.resolve_directory()
    target.mkdir(mode=0o700, exist_ok=False)
    merged.save_pretrained(target, safe_serialization=True)
    # Preserve the original architecture, generation settings, tokenizer and
    # processor bytes, not a tokenizer/config reconstructed by the trainer.
    for entry in checkpoint.files:
        if entry.path.endswith(".safetensors") or entry.path == "model.safetensors.index.json":
            continue
        copied = target / entry.path
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline / entry.path, copied)
    del merged, model, base
    gc.collect()
    # Do not publish a directory that merely contains PEFT-prefixed tensors.
    # Plain loading also detects an incomplete or architecture-incompatible save.
    names = _state_layout(target)
    if any(name not in native_keys for name in names):
        raise RuntimeError("merged checkpoint contains non-native model weight keys")
    reloaded = _load_plain_model(architecture, target)
    if set(reloaded.state_dict()) != native_keys:
        raise RuntimeError("reloaded checkpoint has different native model keys")
    del reloaded
    gc.collect()
    candidate = capture_checkpoint(target)
    if (candidate.policy.tokenizer_digest, candidate.policy.chat_template_digest) != (
        checkpoint.policy.tokenizer_digest,
        checkpoint.policy.chat_template_digest,
    ):
        raise RuntimeError("LoRA export changed the tokenizer or chat template")
    checkpoint.resolve_directory()
    return candidate


def _export_paths(baseline, trainer_export, destination, task_root):
    baseline = baseline.resolve()
    root = Path(task_root)
    source, target = Path(trainer_export), Path(destination)
    for path in (root, source, target):
        if not path.is_absolute() or path != path.resolve():
            raise ValueError("LoRA export paths must be absolute, canonical, and symlink-free")
    if not root.is_dir() or root == Path(root.anchor):
        raise ValueError("LoRA export requires an existing task-owned directory")
    for path in (source, target):
        if path == root or not path.is_relative_to(root):
            raise ValueError("LoRA export source and destination must be inside the task root")
        if path.is_relative_to(baseline) or baseline.is_relative_to(path):
            raise ValueError("LoRA export must not overlap the baseline checkpoint")
    if not source.is_dir() or target.exists():
        raise ValueError("LoRA export requires an existing source and a new destination")
    if target.is_relative_to(source) or source.is_relative_to(target):
        raise ValueError("LoRA export source and destination must not overlap")
    if not target.parent.is_dir():
        raise ValueError("LoRA export destination parent must already exist")
    return source, target


def _state_layout(directory: Path) -> dict[str, Path]:
    """Read tensor names without loading the full frozen base into memory."""
    from safetensors import safe_open

    index_path = directory / "model.safetensors.index.json"
    single_path = directory / "model.safetensors"
    if index_path.is_file() and single_path.exists():
        raise ValueError("checkpoint contains both single-file and indexed weights")
    expected = None
    if index_path.is_file():
        if index_path.is_symlink():
            raise ValueError("checkpoint weight index must not be a symlink")
        expected = json.loads(index_path.read_text()).get("weight_map")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("checkpoint weight index must contain a nonempty weight_map")
        if any(
            not isinstance(key, str)
            or not key
            or not isinstance(name, str)
            or not name.endswith(".safetensors")
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            for key, name in expected.items()
        ):
            raise ValueError("checkpoint weight index contains an invalid tensor/shard path")
        shards = {directory / name for name in expected.values()}
    else:
        shards = {single_path}
    if set(directory.rglob("*.safetensors")) != shards:
        raise ValueError("checkpoint has missing or unindexed safetensors shards")
    layout = {}
    for shard in sorted(shards):
        if not shard.is_file() or shard.resolve() != shard or not shard.is_relative_to(directory):
            raise ValueError("checkpoint shards must be regular, contained, symlink-free files")
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in layout:
                    raise ValueError(f"duplicate checkpoint tensor: {key}")
                if (
                    expected is not None
                    and expected.get(key) != shard.relative_to(directory).as_posix()
                ):
                    raise ValueError(f"checkpoint weight index does not match tensor: {key}")
                layout[key] = shard
    if not layout or (expected is not None and set(layout) != set(expected)):
        raise ValueError("checkpoint tensors do not match the declared weight index")
    return layout


def _read_adapters(directory: Path) -> dict:
    from safetensors import safe_open

    layout = _state_layout(directory)
    adapters = {}
    for key, shard in layout.items():
        if ".modules_to_save." in key:
            raise ValueError("LoRA export does not support additional trainable base modules")
        if "lora_" not in key:
            continue
        match = _ADAPTER_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"unsupported LoRA tensor name: {key}")
        normalized = match[1] + ".weight"
        if normalized in adapters:
            raise ValueError(f"duplicate LoRA adapter tensor: {normalized}")
        with safe_open(shard, framework="pt", device="cpu") as handle:
            adapters[normalized] = handle.get_tensor(key)
    if not adapters:
        raise ValueError("trainer export contains no LoRA adapter weights")
    return adapters


def _load_exact_adapters(model, adapters):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if set(expected) != set(adapters):
        raise ValueError(
            "trainer LoRA tensors do not match the configured model: "
            f"missing={sorted(set(expected) - set(adapters))}, "
            f"unexpected={sorted(set(adapters) - set(expected))}"
        )
    for key, value in adapters.items():
        if (
            not value.is_floating_point()
            or value.shape != expected[key].shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"LoRA tensor has an invalid dtype, shape or nonfinite values: {key}")
    result = set_peft_model_state_dict(model, adapters)
    if result.unexpected_keys:
        raise RuntimeError(f"PEFT rejected adapter tensors: {result.unexpected_keys}")
    loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
    if any(not torch.equal(loaded[key].to(value.dtype), value) for key, value in adapters.items()):
        raise RuntimeError("PEFT did not load every trainer adapter tensor exactly")


def _load_plain_model(architecture, directory):
    import torch

    model, info = architecture.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        output_loading_info=True,
    )
    if any(
        info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise RuntimeError(f"plain model checkpoint did not load exactly: {info}")
    return model

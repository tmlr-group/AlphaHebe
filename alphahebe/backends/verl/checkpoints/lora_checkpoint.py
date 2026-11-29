"""Save FSDP2 LoRA exports without gathering the frozen base model."""

from pathlib import Path

import torch
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict


def save_lora_checkpoint(manager, local_path, global_step, max_ckpt_to_keep):
    """Collect only trainable adapters; the caller owns the frozen base artifact."""
    model = manager.model
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    if not trainable or any(
        not (name.endswith(".lora_A.default.weight") or name.endswith(".lora_B.default.weight"))
        for name in trainable
    ):
        raise ValueError("FP32 Qwen checkpoint requires only default LoRA A/B trainable weights")
    # FSDP2 state_dict() returns local DTensors. DCP removes frozen parameters
    # before its full-state gather; cpu_offload alone removes them too late.
    state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True),
    )
    error = None
    if manager.rank == 0:
        try:
            _write_adapter_checkpoint(manager, local_path, state, trainable)
            manager.register_checkpoint(local_path, max_ckpt_to_keep)
            print(
                f"QwenFP32Engine saved {len(trainable)} FP32 LoRA tensors at step {global_step}",
                flush=True,
            )
        except Exception as exc:
            error = exc
    # Every rank must learn the outcome before entering a later collective.
    failed = [error is not None]
    torch.distributed.broadcast_object_list(failed, src=0)
    if error is not None:
        raise error
    if failed[0]:
        raise RuntimeError("Rank zero failed to save the FP32 LoRA checkpoint")


def _write_adapter_checkpoint(manager, local_path, state, trainable):
    if not trainable.issubset(state):
        raise ValueError("FSDP2 checkpoint is missing trainable LoRA weights")
    adapters = {name: state[name].detach().contiguous() for name in sorted(trainable)}
    if any(
        value.dtype != torch.float32 or not torch.isfinite(value).all()
        for value in adapters.values()
    ):
        raise ValueError("FP32 Qwen checkpoint contains invalid adapter values")
    from safetensors.torch import save_file

    destination = Path(local_path) / "huggingface"
    destination.mkdir(parents=True, exist_ok=True)
    save_file(adapters, destination / "model.safetensors", metadata={"format": "pt"})
    model = manager.model
    model.config.save_pretrained(destination)
    if manager.processing_class is not None:
        manager.processing_class.save_pretrained(destination)
    manager._save_lora_train_meta(local_path, model)

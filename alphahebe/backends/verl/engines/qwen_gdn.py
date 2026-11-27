"""FP32 Q/K normalization for the cache-free Qwen3.5 native actor.

The HF 5.9 fallback reduces BF16 squares before converting to FP32. vLLM
normalizes in FP32 and casts the result once. The captured 27B trace needs
that same accumulation policy for its rollout/actor likelihood contract.
"""

from collections import Counter
from importlib.metadata import version

import torch
from verl.workers.engine import EngineRegistry
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


def l2norm(values, dim=-1, eps=1e-6):
    working = values.float() if values.dtype in (torch.bfloat16, torch.float16) else values
    result = working * torch.rsqrt(working.square().sum(dim=dim, keepdim=True) + eps)
    return result.to(values.dtype)


def normalized_chunk(query, key, value, g, beta, *, use_qk_l2norm_in_kernel=False, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    if use_qk_l2norm_in_kernel:
        query, key = l2norm(query), l2norm(key)
    return torch_chunk_gated_delta_rule(
        query, key, value, g, beta, use_qk_l2norm_in_kernel=False, **kwargs
    )


def prepare_model(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        torch_chunk_gated_delta_rule,
    )

    if version("transformers") != "5.9.0":
        raise RuntimeError("The qualified Qwen GDN actor requires Transformers 5.9.0")
    layers = [module for module in model.modules() if isinstance(module, Qwen3_5GatedDeltaNet)]
    if not layers:
        raise ValueError("Qwen GDN actor found no supported dense Qwen3.5 layers")
    for layer in layers:
        if layer.chunk_gated_delta_rule not in (torch_chunk_gated_delta_rule, normalized_chunk):
            raise ValueError("Qwen GDN actor requires the qualified HF Torch fallback")
    for layer in layers:
        layer.chunk_gated_delta_rule = normalized_chunk
    return len(layers)


@EngineRegistry.register("language_model", ["fsdp", "fsdp2"], device="cuda", vendor="hebe_qwen_gdn")
class QwenGDNEngine(FSDPEngineWithLMHead):
    def initialize(self):
        super().initialize()
        layers = prepare_model(self.module)
        print(f"QwenGDNEngine: FP32 Q/K normalization enabled in {layers} GDN layers", flush=True)


def fp32_inventory(model):
    parameters = [value for value in model.parameters() if value.is_floating_point()]
    buffers = [value for value in model.buffers() if value.is_floating_point()]
    if any(value.dtype != torch.float32 for value in parameters + buffers):
        raise ValueError("FP32 Qwen actor has a non-FP32 floating parameter or buffer")
    return {
        "parameters": dict(Counter(str(value.dtype) for value in parameters)),
        "buffers": dict(Counter(str(value.dtype) for value in buffers)),
        "meta_parameters": sum(value.is_meta for value in parameters),
    }


@EngineRegistry.register(
    "language_model", ["fsdp", "fsdp2"], device="cuda", vendor="hebe_qwen_fp32"
)
class QwenFP32Engine(FSDPEngineWithLMHead):
    def _build_module(self):
        module = super()._build_module().float()
        print(f"QwenFP32Engine before FSDP offload: {fp32_inventory(module)}", flush=True)
        return module

    def initialize(self):
        super().initialize()
        inventory = fp32_inventory(self.module)
        if inventory["meta_parameters"]:
            raise ValueError("FP32 Qwen actor still has unmaterialized model parameters")
        print(f"QwenFP32Engine initialized: {inventory}", flush=True)

    def save_checkpoint(
        self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None, **kwargs
    ):
        from verl.utils.fsdp_utils import fsdp_version

        manager = self.checkpoint_manager
        if (
            fsdp_version(self.module) == 2
            and getattr(self.module, "peft_config", None)
            and manager.checkpoint_save_contents == ["hf_model"]
            and not hdfs_path
        ):
            from alphahebe.backends.verl.checkpoints.lora_checkpoint import save_lora_checkpoint

            return save_lora_checkpoint(manager, local_path, global_step, max_ckpt_to_keep)
        return super().save_checkpoint(
            local_path, hdfs_path, global_step, max_ckpt_to_keep, **kwargs
        )

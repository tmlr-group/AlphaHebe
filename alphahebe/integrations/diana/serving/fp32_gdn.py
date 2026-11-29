"""FP32 Qwen GDN serving with the same differentiable reference used by the actor.

Optional vLLM 0.19.1/0.24 worker; selected only by the explicit torch GDN profile.
"""

import os

os.environ["TRITON_F32_DEFAULT"] = "ieee"
os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import torch
from vllm.v1.worker.gpu_worker import Worker


def fp32_chunk(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
    chunk_indices=None,
    chunk_offsets=None,
    core_attn_out=None,
):
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import torch_chunk_gated_delta_rule

    if q.dtype != torch.float32 or k.dtype != torch.float32 or v.dtype != torch.float32:
        raise ValueError("Torch GDN requires FP32 query, key and value")
    if scale is not None and scale != q.shape[-1] ** -0.5:
        raise ValueError("Unexpected GDN scaling")
    groups = v.shape[2] // q.shape[2]
    if groups > 1:
        q = q.repeat_interleave(groups, dim=2)
        k = k.repeat_interleave(groups, dim=2)
    bounds = [0, q.shape[1]] if cu_seqlens is None else cu_seqlens.tolist()
    if q.shape[0] != 1:
        raise ValueError("Packed vLLM GDN batch must have leading dimension one")
    outputs, states = [], []
    with torch.autocast("cuda", enabled=False):
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            state = (
                None
                if initial_state is None
                else initial_state[i : i + 1].transpose(-1, -2).contiguous()
            )
            out, last = torch_chunk_gated_delta_rule(
                q[:, start:end],
                k[:, start:end],
                v[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                initial_state=state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            outputs.append(out)
            if last is not None:
                states.append(last.transpose(-1, -2).contiguous())
    output = torch.cat(outputs, dim=1)
    if core_attn_out is not None:
        core_attn_out.view(-1).copy_(output.view(-1))
        output = core_attn_out.view_as(output)
    return output, torch.cat(states, dim=0) if states else None


class FP32GDNWorker(Worker):
    def __init__(self, *args, **kwargs):
        from importlib.metadata import version

        release = version("vllm")
        if release == "0.19.1":
            from vllm.model_executor.layers.mamba import gdn_linear_attn as gdn
        elif release == "0.24.0":
            from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

            from alphahebe.integrations.diana.serving.fp32_lora import install

            install()
        else:
            raise RuntimeError("FP32 GDN worker requires vLLM 0.19.1 or 0.24.0")

        gdn.fla_chunk_gated_delta_rule = fp32_chunk
        from vllm.v1.attention.backends import flex_attention as flex
        from vllm.v1.attention.backends.flex_attention import FlexAttentionImpl

        kernel_options = flex.get_kernel_options

        def fp32_tiles(query, block_m, block_n, direct):
            options = kernel_options(query, block_m, block_n, direct)
            if query.dtype == torch.float32:
                options.update(BLOCK_M=16, BLOCK_N=16)
            return options

        flex.get_kernel_options = fp32_tiles
        original = FlexAttentionImpl.forward

        def read_strided_cache(self, layer, query, key, value, kv_cache, *args, **kwargs):
            # vLLM writes the live cache in do_kv_cache_update before this read.
            # 0.24 unbinds axis 1 before flattening blocks/tokens. Store K/V in
            # separate contiguous planes, preserving the public cache shape.
            cache = readable_cache(kv_cache, release)
            return original(self, layer, query, key, value, cache, *args, **kwargs)

        FlexAttentionImpl.forward = read_strided_cache
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        super().__init__(*args, **kwargs)


def readable_cache(cache, release):
    if release == "0.24.0" and cache.numel():
        return cache.transpose(0, 1).contiguous().transpose(0, 1)
    return cache.contiguous()

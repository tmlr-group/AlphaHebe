"""FP32 LoRA through vLLM 0.24's Torch reference operations.

The Triton shrink kernel only accepts half-precision activations. The explicit
FP32 worker installs these adapters; other dtypes keep their existing kernels.
"""

import torch
from vllm.lora.ops import torch_ops
from vllm.lora.punica_wrapper.punica_gpu import PunicaWrapperGPU

_SHRINK = PunicaWrapperGPU.add_shrink
_EXPAND = PunicaWrapperGPU.add_expand


def add_shrink(self, output, inputs, weights, scale, **kwargs):
    if inputs.dtype != torch.float32:
        return _SHRINK(self, output, inputs, weights, scale, **kwargs)
    if any(weight.dtype != torch.float32 for weight in weights):
        raise ValueError("FP32 LoRA requires FP32 adapter weights")
    inputs = inputs.reshape(-1, inputs.shape[-1])
    indices = self.token_lora_indices[: inputs.shape[0]]
    active = torch.nonzero(indices >= 0, as_tuple=True)[0]
    output.zero_()
    for slot, weight in enumerate(weights):
        weight = weight.to(inputs.device)
        result = torch.zeros(
            (active.numel(), output.shape[-1]), dtype=output.dtype, device=output.device
        )
        if active.numel():
            torch_ops.bgmv_shrink(inputs[active], weight, result, indices[active], scale)
            output[slot].index_copy_(0, active, result)


def add_expand(
    self,
    output,
    inputs,
    weights,
    output_slices,
    offset_start=0,
    add_inputs=True,
    **kwargs,
):
    if output.dtype != torch.float32:
        return _EXPAND(
            self, output, inputs, weights, output_slices, offset_start, add_inputs, **kwargs
        )
    if any(weight.dtype != torch.float32 for weight in weights):
        raise ValueError("FP32 LoRA requires FP32 adapter weights")
    output = output.reshape(-1, output.shape[-1])
    indices = self.token_lora_indices[: output.shape[0]]
    active = torch.nonzero(indices >= 0, as_tuple=True)[0]
    offset = offset_start
    for slot, (weight, size) in enumerate(zip(weights, output_slices, strict=True)):
        weight = weight.to(output.device)
        target = output[:, offset : offset + size]
        if not add_inputs:
            target.zero_()
        if active.numel():
            result = target[active].clone()
            # TP gathers and rank padding can widen the input buffer. vLLM's
            # Triton kernel reads only the rank consumed by this B matrix.
            torch_ops.bgmv_expand_slice(
                inputs[slot, active, : weight.shape[-1]],
                weight[..., :size, :],
                result,
                indices[active],
                0,
                size,
                add_inputs,
            )
            target.index_copy_(0, active, result)
        offset += size


def install():
    PunicaWrapperGPU.add_shrink = add_shrink
    PunicaWrapperGPU.add_expand = add_expand

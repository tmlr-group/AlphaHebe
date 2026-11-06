"""Keep vLLM 0.24 packed GDN beta in FP32, matching upstream PR 53877.

The installed kernel rounds beta to its b-input dtype. Passing unchanged b
values in FP32 removes that round-trip without editing installed vendor files.
"""

from importlib.metadata import version

from vllm.v1.worker.gpu_worker import Worker


def packed_decode_fp32_beta(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    scale,
    initial_state,
    out,
    ssm_state_indices,
    use_qk_l2norm_in_kernel=False,
):
    from vllm.model_executor.layers.fla.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    return fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b.float(),
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


class GDNPrecisionWorker(Worker):
    def __init__(self, *args, **kwargs):
        if version("vllm") != "0.24.0":
            raise RuntimeError("The qualified packed GDN worker requires vLLM 0.24.0")
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn

        qwen_gdn_linear_attn.fused_recurrent_gated_delta_rule_packed_decode = (
            packed_decode_fp32_beta
        )
        super().__init__(*args, **kwargs)

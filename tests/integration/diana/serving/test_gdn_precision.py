"""The packed recurrent state retains an FP32 beta with BF16 activations."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an explicitly selected GPU")
def test_packed_decode_keeps_beta_in_fp32(monkeypatch):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn
    from vllm.v1.worker.gpu_worker import Worker

    from alphahebe.integrations.diana.serving.gdn_precision import (
        GDNPrecisionWorker,
        packed_decode_fp32_beta,
    )

    original = qwen_gdn_linear_attn.fused_recurrent_gated_delta_rule_packed_decode
    monkeypatch.setattr(
        qwen_gdn_linear_attn, "fused_recurrent_gated_delta_rule_packed_decode", original
    )
    monkeypatch.setattr(Worker, "__init__", lambda self: None)
    GDNPrecisionWorker()
    assert (
        qwen_gdn_linear_attn.fused_recurrent_gated_delta_rule_packed_decode
        is packed_decode_fp32_beta
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    mixed = torch.ones((1, 3), device=device, dtype=dtype)
    a = torch.zeros((1, 1), device=device, dtype=dtype)
    b = torch.full((1, 1), 0.5, device=device, dtype=dtype)
    parameters = torch.zeros((1,), device=device, dtype=dtype)
    indices = torch.ones((1,), device=device, dtype=torch.int32)
    state = torch.zeros((2, 1, 1, 1), device=device, dtype=torch.float32)
    output = torch.empty((1, 1, 1, 1), device=device, dtype=dtype)
    qwen_gdn_linear_attn.fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed,
        a=a,
        b=b,
        A_log=parameters,
        dt_bias=parameters,
        scale=1.0,
        initial_state=state,
        out=output,
        ssm_state_indices=indices,
    )
    torch.testing.assert_close(
        state[1, 0, 0, 0], torch.sigmoid(b.float()).squeeze(), rtol=1e-6, atol=1e-6
    )

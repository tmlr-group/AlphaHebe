"""FP32 adapter arithmetic and the hybrid cache boundary used by vLLM 0.24."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")


@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("cpu_tables", [True, False])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an explicitly selected GPU")
def test_fp32_lora_matches_dense_updates_with_tp_padding_and_inactive_rows(add_inputs, cpu_tables):
    from alphahebe.integrations.diana.serving.fp32_lora import add_expand, add_shrink

    device = torch.device("cuda:0")
    table_device = "cpu" if cpu_tables else device
    torch.random.default_generator.manual_seed(23)
    indices = torch.tensor([0, -1, 1, 0, 1], device=device)
    metadata = SimpleNamespace(token_lora_indices=indices)
    inputs = torch.randn(5, 7, device=device)
    weights_a = tuple(torch.randn(2, 1, 3, 7, device=table_device) for _ in range(2))
    weights_b = (
        torch.randn(2, 1, 4, 3, device=table_device),
        torch.randn(2, 1, 6, 3, device=table_device),
    )
    buffer = torch.full((2, 5, 6), float("nan"), device=device)
    add_shrink(metadata, buffer, inputs, weights_a, 0.7)
    assert torch.count_nonzero(buffer[:, :, 3:]) == 0
    assert torch.count_nonzero(buffer[:, 1]) == 0
    baseline = torch.randn(5, 12, device=device)
    output = baseline.clone()
    gathered = torch.cat((buffer, buffer), dim=-1)
    add_expand(metadata, output, gathered, weights_b, (4, 6), 1, add_inputs)
    reference = baseline.double().clone()
    if not add_inputs:
        reference[:, 1:11] = 0
    for row, adapter in enumerate(indices.tolist()):
        if adapter < 0:
            continue
        offset = 1
        for weight_a, weight_b in zip(weights_a, weights_b, strict=True):
            hidden = inputs[row].double() @ weight_a[adapter, 0].to(device).double().T
            delta = (hidden * 0.7) @ weight_b[adapter, 0].to(device).double().T
            reference[row, offset : offset + weight_b.shape[-2]] += delta
            offset += weight_b.shape[-2]
    torch.testing.assert_close(output, reference.float(), atol=5e-6, rtol=1e-5)


def test_fp32_adapter_rejects_reduced_precision_weights():
    from alphahebe.integrations.diana.serving.fp32_lora import add_shrink

    with pytest.raises(ValueError, match="FP32 adapter weights"):
        add_shrink(
            SimpleNamespace(token_lora_indices=torch.tensor([0])),
            torch.zeros(1, 1, 2),
            torch.ones(1, 3),
            (torch.ones(1, 1, 2, 3, dtype=torch.bfloat16),),
            1.0,
        )


def test_non_fp32_adapter_delegates_to_existing_kernel(monkeypatch):
    from alphahebe.integrations.diana.serving import fp32_lora

    calls = []
    monkeypatch.setattr(fp32_lora, "_SHRINK", lambda *args, **kwargs: calls.append(args))
    inputs = torch.ones(1, 3, dtype=torch.bfloat16)
    fp32_lora.add_shrink(None, None, inputs, (), 1.0)
    assert calls[0][2] is inputs


def test_hybrid_cache_preserves_values_and_exposes_flattenable_kv_planes():
    from alphahebe.integrations.diana.serving.fp32_gdn import readable_cache

    original = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 1, 4)
    cache = original.permute(0, 2, 1, 3, 4)
    with pytest.raises(RuntimeError):
        cache.contiguous().unbind(1)[0].view(-1, 1, 4)
    actual = readable_cache(cache, "0.24.0")
    assert torch.equal(actual, cache)
    for before, after in zip(cache.unbind(1), actual.unbind(1), strict=True):
        assert torch.equal(after.view(-1, 1, 4), before.reshape(-1, 1, 4))
    assert readable_cache(torch.empty(0), "0.24.0").numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an explicitly selected GPU")
def test_fp32_chunk_preserves_packed_sequences_state_layout_and_output_buffer():
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        torch_chunk_gated_delta_rule,
    )

    from alphahebe.integrations.diana.serving.fp32_gdn import fp32_chunk

    torch.random.default_generator.manual_seed(23)
    query = torch.randn(1, 7, 1, 8, device="cuda:0")
    key = torch.randn_like(query)
    value = torch.randn(1, 7, 2, 16, device="cuda:0")
    g = -torch.rand(1, 7, 2, device="cuda:0")
    beta = torch.rand_like(g)
    state = torch.randn(2, 2, 16, 8, device="cuda:0")
    destination = torch.empty_like(value)
    output, actual_state = fp32_chunk(
        query,
        key,
        value,
        g,
        beta,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=torch.tensor([0, 3, 7], device="cuda:0"),
        use_qk_l2norm_in_kernel=True,
        chunk_indices=torch.tensor([[0, 0], [1, 0]], device="cuda:0"),
        core_attn_out=destination,
    )
    assert output.data_ptr() == destination.data_ptr()
    expected_outputs, expected_states = [], []
    for index, (start, end) in enumerate(((0, 3), (3, 7))):
        expected, last = torch_chunk_gated_delta_rule(
            query[:, start:end].repeat_interleave(2, dim=2),
            key[:, start:end].repeat_interleave(2, dim=2),
            value[:, start:end],
            g[:, start:end],
            beta[:, start:end],
            initial_state=state[index : index + 1].transpose(-1, -2),
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        expected_outputs.append(expected)
        expected_states.append(last.transpose(-1, -2))
    torch.testing.assert_close(output, torch.cat(expected_outputs, dim=1))
    torch.testing.assert_close(actual_state, torch.cat(expected_states))

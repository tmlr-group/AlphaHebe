"""Captured GDN normalization accuracy and differentiable actor behavior."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("verl")


@pytest.fixture
def gdn():
    from alphahebe.backends.verl.engines import qwen_gdn

    return qwen_gdn


def test_captured_bf16_query_matches_high_precision_normalization(gdn):
    fixture = Path(__file__).parents[2] / "fixtures" / "qwen_gdn_query.json"
    values = torch.tensor(json.loads(fixture.read_text())["values"], dtype=torch.bfloat16)
    reference = values.double()
    reference = reference / (reference.square().sum() + 1e-6).sqrt()
    assert torch.equal(gdn.l2norm(values), reference.to(values.dtype))


def test_double_precision_normalization_preserves_gradients(gdn):
    values = torch.tensor([[0.3, -0.7, 0.2], [0.5, 0.4, -0.6]], dtype=torch.float64)
    values.requires_grad_()
    assert torch.autograd.gradcheck(gdn.l2norm, (values,))


def test_bf16_normalization_has_finite_nonzero_gradients(gdn):
    values = torch.tensor([[0.3, -0.7, 0.2]], dtype=torch.bfloat16, requires_grad=True)
    result = gdn.l2norm(values)
    result[0, 0].float().backward()
    assert result.dtype == values.dtype
    assert torch.isfinite(values.grad).all()
    assert torch.count_nonzero(values.grad)


def test_prepared_gdn_layer_preserves_weights_and_backpropagates(gdn):
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    config = Qwen3_5TextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["linear_attention"],
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
    )
    torch.random.default_generator.manual_seed(23)
    layer = Qwen3_5GatedDeltaNet(config, layer_idx=0).to(torch.bfloat16)
    before = {key: value.detach().clone() for key, value in layer.state_dict().items()}
    assert gdn.prepare_model(layer) == 1
    assert gdn.prepare_model(layer) == 1
    assert layer.chunk_gated_delta_rule is gdn.normalized_chunk
    assert all(torch.equal(value, before[key]) for key, value in layer.state_dict().items())
    inputs = torch.randn(2, 17, 32, dtype=torch.bfloat16, requires_grad=True)
    output = layer(inputs, attention_mask=torch.ones(2, 17))
    output.float().square().mean().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(inputs.grad).all()
    assert torch.count_nonzero(inputs.grad)
    assert torch.isfinite(layer.in_proj_qkv.weight.grad).all()
    assert torch.count_nonzero(layer.in_proj_qkv.weight.grad)


def test_unqualified_model_is_rejected_without_registration_changes(gdn):
    with pytest.raises(ValueError, match="no supported dense"):
        gdn.prepare_model(torch.nn.Linear(3, 3))


def test_fp32_engine_converts_and_checks_parameters_and_buffers_before_offload(gdn, monkeypatch):
    model = torch.nn.Linear(3, 3).to(torch.bfloat16)
    model.register_buffer("probe_buffer", torch.ones(3, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="non-FP32"):
        gdn.fp32_inventory(model)
    monkeypatch.setattr(gdn.FSDPEngineWithLMHead, "_build_module", lambda self: model)
    engine = object.__new__(gdn.QwenFP32Engine)
    result = engine._build_module()
    assert result is model
    assert all(value.dtype == torch.float32 for value in model.parameters())
    assert all(value.dtype == torch.float32 for value in model.buffers())
    assert gdn.fp32_inventory(model)["meta_parameters"] == 0


@pytest.mark.parametrize(
    "vendor,engine_name", [("hebe_qwen_gdn", "QwenGDNEngine"), ("hebe_qwen_fp32", "QwenFP32Engine")]
)
def test_ray_setup_hook_registers_engine_in_fresh_worker(tmp_path, vendor, engine_name):
    pytest.importorskip("ray")
    program = """
import sys
from ray._private.runtime_env.setup_hook import load_and_execute_setup_hook_module
from verl.workers.engine import EngineRegistry
before = EngineRegistry.get_engine_cls('language_model', 'fsdp2')
assert before.__module__ == 'verl.workers.engine.fsdp.transformer_impl'
error = load_and_execute_setup_hook_module(
    'alphahebe.backends.verl.on_policy.grpo.prepare_qwen_worker'
)
assert error is None, error
after = EngineRegistry.get_engine_cls('language_model', 'fsdp2')
assert after.__module__ == 'alphahebe.backends.verl.engines.qwen_gdn'
assert after.__name__ == sys.argv[1]
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, engine_name],
        cwd=tmp_path,
        env=dict(os.environ, VERL_ENGINE_VENDOR=vendor, VERL_ENGINE_DEVICE="cuda"),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr

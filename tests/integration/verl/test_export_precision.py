"""A small FP32 update must survive HF's automatic dtype selection on reload."""

import json

import pytest

from alphahebe.backends.verl.checkpoints.export_precision import preserve_export_precision


@pytest.mark.parametrize("sharded", [False, True])
def test_auto_reload_preserves_sub_bf16_update(tmp_path, sharded):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from safetensors import safe_open

    model = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
        )
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(1.0 + 2e-7)
    model.save_pretrained(tmp_path, max_shard_size="1KB" if sharded else "5GB")
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config.update(dtype="bfloat16", torch_dtype="bfloat16")
    config_path.write_text(json.dumps(config))
    original_weights = {path.name: path.read_bytes() for path in tmp_path.glob("*.safetensors")}
    rounded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype="auto")
    assert next(rounded.parameters()).dtype == torch.bfloat16
    assert not torch.equal(next(rounded.parameters()).float(), next(model.parameters()))

    preserve_export_precision(tmp_path)

    reloaded = transformers.AutoModelForCausalLM.from_pretrained(tmp_path, dtype="auto")
    assert next(reloaded.parameters()).dtype == torch.float32
    for path in tmp_path.glob("*.safetensors"):
        assert path.read_bytes() == original_weights[path.name]
        with safe_open(path, framework="pt") as handle:
            for key in handle.keys():
                assert torch.equal(reloaded.state_dict()[key], handle.get_tensor(key))
    config = json.loads(config_path.read_text())
    assert config["dtype"] == config["torch_dtype"] == "float32"


@pytest.mark.parametrize("kind", ["empty", "mixed", "quantized"])
def test_rejects_unsupported_export_without_mutating_config(tmp_path, kind):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    config = tmp_path / "config.json"
    config.write_text('{"dtype":"bfloat16"}')
    if kind != "empty":
        state = {"weight": torch.ones(2)}
        state["other"] = torch.ones(2, dtype=torch.bfloat16 if kind == "mixed" else torch.int8)
        safetensors.save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="one supported floating dtype"):
        preserve_export_precision(tmp_path)
    assert config.read_text() == '{"dtype":"bfloat16"}'

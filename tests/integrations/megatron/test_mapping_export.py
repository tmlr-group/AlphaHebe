"""Real safetensors exports honor caller paths, precision and nonfloat buffers."""

# ruff: noqa: E402 -- Optional runtime checks precede dependent imports.

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from safetensors.torch import load_file
from torch.distributed.checkpoint import save as save_checkpoint

from alphahebe.integrations.megatron.converters import get_converter
from alphahebe.integrations.megatron.converters import mapping as implementation
from alphahebe.integrations.megatron.converters.qwen2 import _load_mcore_state_dict


def _source(monkeypatch):
    tensors = {
        "weight": torch.tensor([1.0001], dtype=torch.float32),
        "indices": torch.tensor([16777217], dtype=torch.int64),
        "enabled": torch.tensor([True, False], dtype=torch.bool),
    }
    monkeypatch.setattr(implementation, "_latest_iter_dir", lambda directory: directory)
    monkeypatch.setattr(implementation, "_load_mcore_state_dict", lambda directory: tensors)
    mapping = {
        "num_layers": 1,
        "rules": [{"from": name, "to": name} for name in tensors],
    }
    return tensors, mapping


def test_pathlike_mapping_and_config_preserve_declared_fp32(tmp_path, monkeypatch):
    original, mapping = _source(monkeypatch)
    mapping_path = tmp_path / "mapping.json"
    config_path = tmp_path / "model.json"
    config = {"model_type": "fixture", "torch_dtype": "float32"}
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "export"

    get_converter("mapping").export(
        tmp_path / "checkpoint", output, mapping=mapping_path, config=config_path
    )

    actual = load_file(output / "model.safetensors")
    assert actual["weight"].dtype == torch.float32
    assert torch.equal(actual["weight"], original["weight"])
    assert json.loads((output / "config.json").read_text()) == config


@pytest.mark.parametrize("field", ["dtype", "torch_dtype"])
@pytest.mark.parametrize("name", ["float16", "bfloat16", "float32", "float64"])
def test_declared_float_precision_keeps_integer_and_boolean_buffers(
    tmp_path, monkeypatch, field, name
):
    original, mapping = _source(monkeypatch)
    output = tmp_path / "export"
    get_converter("mapping").export(
        tmp_path / "checkpoint", output, mapping=mapping, config={field: name}
    )
    actual = load_file(output / "model.safetensors")
    dtype = getattr(torch, name)
    assert actual["weight"].dtype == dtype
    assert torch.equal(actual["weight"], original["weight"].to(dtype))
    for key in ("indices", "enabled"):
        assert actual[key].dtype == original[key].dtype
        assert torch.equal(actual[key], original[key])


@pytest.mark.parametrize("config", [{}, {"dtype": None}, {"torch_dtype": None}])
def test_unspecified_precision_keeps_bf16_default(tmp_path, monkeypatch, config):
    original, mapping = _source(monkeypatch)
    output = tmp_path / "export"
    get_converter("mapping").export(tmp_path / "checkpoint", output, mapping=mapping, config=config)
    actual = load_file(output / "model.safetensors")
    assert actual["weight"].dtype == torch.bfloat16
    assert torch.equal(actual["weight"], original["weight"].to(torch.bfloat16))
    assert actual["indices"].dtype == torch.int64
    assert actual["enabled"].dtype == torch.bool


@pytest.mark.parametrize(
    "config",
    [
        {"dtype": "float32", "torch_dtype": "bfloat16"},
        {"dtype": "auto"},
        {"torch_dtype": "int64"},
        {"dtype": True},
        {"dtype": ["float32"]},
    ],
)
def test_invalid_precision_is_rejected_before_checkpoint_io_or_outputs(
    tmp_path, monkeypatch, config
):
    monkeypatch.setattr(
        implementation,
        "_latest_iter_dir",
        lambda directory: pytest.fail("invalid precision must fail before checkpoint loading"),
    )
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="config.*dtype"):
        get_converter("mapping").export(
            tmp_path / "checkpoint", output, mapping={"rules": []}, config=config
        )
    assert not output.exists()


def test_matching_precision_declarations_are_accepted(tmp_path, monkeypatch):
    original, mapping = _source(monkeypatch)
    output = tmp_path / "export"
    get_converter("mapping").export(
        tmp_path / "checkpoint",
        output,
        mapping=mapping,
        config={"dtype": "float32", "torch_dtype": "float32"},
    )
    assert torch.equal(load_file(output / "model.safetensors")["weight"], original["weight"])


def test_renaming_one_source_to_multiple_targets_exports_values_without_storage_aliases(
    tmp_path, monkeypatch
):
    original, mapping = _source(monkeypatch)
    mapping["rules"] = [
        {"from": name, "to": f"{name}.{copy}"} for name in original for copy in ("first", "second")
    ]
    output = tmp_path / "export"
    get_converter("mapping").export(
        tmp_path / "checkpoint", output, mapping=mapping, config={"dtype": "float32"}
    )
    actual = load_file(output / "model.safetensors")
    assert len(actual) == 2 * len(original)
    for name, value in original.items():
        for copy in ("first", "second"):
            assert actual[f"{name}.{copy}"].dtype == value.dtype
            assert torch.equal(actual[f"{name}.{copy}"], value)


def test_real_native_checkpoint_to_safetensors_preserves_dtype_values_and_scalars(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    iteration = checkpoint / "iter_0000001"
    tensors = {
        "weight": torch.tensor([1.0000000001], dtype=torch.float64),
        "indices": torch.tensor([16777217, 9007199254740993], dtype=torch.int64),
        "enabled": torch.tensor([True, False], dtype=torch.bool),
        "scalar_weight": torch.tensor(1.0000000001, dtype=torch.float64),
        "scalar_index": torch.tensor(16777217, dtype=torch.int64),
        "scalar_enabled": torch.tensor(True, dtype=torch.bool),
        "empty": torch.empty((0,), dtype=torch.float64),
    }
    # Exercise actual DCP metadata and tensor storage, without a process group,
    # GPU, Megatron engine or a mocked checkpoint reader.
    save_checkpoint(
        {**tensors, "optimizer.state": torch.ones(1), "training_note": "not a model tensor"},
        checkpoint_id=iteration,
    )
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")

    restored = _load_mcore_state_dict(iteration)
    assert restored.keys() == tensors.keys()
    for name, value in tensors.items():
        assert restored[name].device.type == "cpu"
        assert restored[name].shape == value.shape
        assert restored[name].dtype == value.dtype
        assert torch.equal(restored[name], value)

    output = tmp_path / "export"
    get_converter("mapping").export(
        checkpoint,
        output,
        mapping={"num_layers": 1, "rules": [{"from": name, "to": name} for name in tensors]},
        config={"dtype": "float64"},
    )
    exported = load_file(output / "model.safetensors")
    assert exported.keys() == tensors.keys()
    for name, value in tensors.items():
        assert exported[name].shape == value.shape
        assert exported[name].dtype == value.dtype
        assert torch.equal(exported[name], value)

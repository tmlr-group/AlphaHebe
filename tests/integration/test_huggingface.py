"""Fail-closed loader validation; these constructed files are NOT loadable weights."""

import json
from dataclasses import replace

import pytest

from alphahebe.integrations.huggingface import capture_checkpoint, validate_checkpoint


@pytest.fixture
def bundle(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"constructed-validation-fixture")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    return tmp_path


def test_capture_and_verify_component_bindings(bundle):
    checkpoint = capture_checkpoint(bundle)
    assert validate_checkpoint(checkpoint) == bundle
    assert checkpoint.tokenizer_files == ("tokenizer.json", "tokenizer_config.json")
    assert checkpoint.template_files == ("tokenizer_config.json",)
    with pytest.raises(ValueError, match="classification"):
        validate_checkpoint(replace(checkpoint, tokenizer_files=("tokenizer_config.json",)))


@pytest.mark.parametrize(
    "filename", ["model.py", "pytorch_model.bin", "unsafe.pt", "unsafe.pth", "adapter_config.json"]
)
def test_rejects_code_pickle_and_adapter_loading(bundle, filename):
    (bundle / filename).write_text("{}")
    with pytest.raises(ValueError, match="unsupported"):
        capture_checkpoint(bundle)


def test_requires_all_sharded_weights(bundle):
    (bundle / "model.safetensors").unlink()
    (bundle / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {"weight": "missing.safetensors"},
            }
        )
    )
    with pytest.raises(ValueError, match="missing/unsupported"):
        capture_checkpoint(bundle)


def test_explicit_template_required(bundle):
    (bundle / "tokenizer_config.json").write_text("{}")
    with pytest.raises(ValueError, match="explicit chat template"):
        capture_checkpoint(bundle)


def test_external_template_file_has_separate_identity(bundle):
    (bundle / "chat_template.jinja").write_text("{{ messages }}")
    checkpoint = capture_checkpoint(bundle)
    assert checkpoint.template_files == ("chat_template.jinja",)
    assert "chat_template.jinja" not in checkpoint.tokenizer_files

"""Fail-closed loader validation; these constructed files are NOT loadable weights."""

import json
import sys
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.bindings.huggingface import (
    capture_checkpoint,
    load_checkpoint,
    resolve_checkpoint,
    validate_checkpoint,
)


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


def test_loading_published_checkpoint_does_not_rehash_weights(bundle, monkeypatch):
    checkpoint = capture_checkpoint(bundle)
    observed = []

    def forbid_verification(*args, **kwargs):
        pytest.fail("runtime loading must not rehash published model weights")

    class ConstructedLoader:
        @staticmethod
        def from_pretrained(directory, **settings):
            assert directory == bundle
            assert settings["local_files_only"]
            assert not settings["trust_remote_code"]
            observed.append(settings)
            return SimpleNamespace(to=lambda device: model)

    model = SimpleNamespace(eval=lambda: None)
    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoModelForCausalLM=ConstructedLoader, AutoTokenizer=ConstructedLoader),
    )
    loaded, _ = load_checkpoint(checkpoint)
    assert loaded is model
    assert len(observed) == 2


def test_publication_resolution_preserves_explicit_content_audits(bundle):
    checkpoint = capture_checkpoint(bundle)
    weights = bundle / "model.safetensors"
    weights.write_bytes(b"x" * weights.stat().st_size)
    assert resolve_checkpoint(checkpoint) == bundle
    with pytest.raises(ValueError, match="contents differ"):
        validate_checkpoint(checkpoint)


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_training_admission_does_not_rehash_weights(bundle, monkeypatch, algorithm):
    from alphahebe.backends.verl.offline import sft
    from alphahebe.backends.verl.on_policy import grpo
    from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan

    checkpoint = capture_checkpoint(bundle)

    def forbid_verification(*args, **kwargs):
        pytest.fail("training admission must not rehash published model weights")

    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    monkeypatch.setattr(sft, "verify_runtime", lambda: {})
    monkeypatch.setattr(sft, "preflight_training", lambda *args, **kwargs: None)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "nohash-regression")
    request = {
        "checkpoint": asdict(checkpoint),
        "output_dir": str(bundle / "forbidden-output"),
        "total_steps": 2,
        "learning_rate": 0.001,
        "micro_batch_size": 2,
    }
    if algorithm == "sft":
        request.update(
            batch_path=str(bundle / "missing-batch.json"),
            batch_sha256="unused",
            batch_size=4,
            max_sequence_length=64,
            seed=23,
            lora=None,
        )
        with pytest.raises(ValueError, match="batch_path"):
            sft.run_request(request)
    else:
        plan = SamplingPlan("nohash", checkpoint.policy, ("task",), 2, 4, 1.0, 23)
        request.update(
            sampling_plan=asdict(plan),
            training_envelope={
                "configuration": {
                    "benchmark_name": "custom",
                    "scorer_name": "exact_match",
                    "benchmark_config": {
                        "problems": [{"id": "task", "problem": "choose", "answer": "red"}]
                    },
                }
            },
            max_prompt_tokens=64,
        )
        with pytest.raises(ValueError, match="outside the baseline"):
            grpo.run_request(request)

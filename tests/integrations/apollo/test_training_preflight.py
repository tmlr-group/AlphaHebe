"""Import failures must surface before collecting expensive native trajectories."""

from types import SimpleNamespace

import pytest

from alphahebe.integrations.apollo import provenance


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_incompatible_binary_stops_preflight_with_original_cause(monkeypatch, algorithm):
    error = ImportError("flash_attn_2_cuda: undefined symbol CUDAStream.query")

    def load(name):
        if name == "flash_attn":
            raise error
        pytest.fail("trainer must not load after a broken attention extension")

    monkeypatch.setattr(provenance, "import_module", load)
    with pytest.raises(RuntimeError, match="before sampling") as caught:
        provenance.preflight_training(algorithm)
    assert caught.value.__cause__ is error


def test_missing_trainer_dependency_is_not_treated_as_readiness(monkeypatch):
    def load(name):
        if name != "flash_attn":
            raise ModuleNotFoundError("missing trainer dependency")

    monkeypatch.setattr(provenance, "import_module", load)
    with pytest.raises(RuntimeError, match="preflight failed"):
        provenance.preflight_training("sft")


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_importable_but_incompatible_peft_fails_before_sampling(monkeypatch, algorithm):
    class OldConfig:
        def __init__(self, *, task_type, r, lora_alpha, target_modules, bias):
            pass

    monkeypatch.setattr(
        provenance, "import_module", lambda name: SimpleNamespace(LoraConfig=OldConfig)
    )
    with pytest.raises(RuntimeError, match="before sampling") as caught:
        provenance.preflight_training(algorithm, lora=True)
    assert isinstance(caught.value.__cause__, TypeError)
    assert "target_parameters" in str(caught.value.__cause__)


def test_full_weight_training_does_not_require_lora_constructor(monkeypatch):
    def load(name):
        assert name != "peft"

    monkeypatch.setattr(provenance, "import_module", load)
    provenance.preflight_training("sft")

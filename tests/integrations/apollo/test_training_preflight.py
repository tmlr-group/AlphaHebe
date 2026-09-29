"""Import failures must surface before collecting expensive native trajectories."""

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

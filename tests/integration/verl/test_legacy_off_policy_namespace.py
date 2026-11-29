"""Old custom recipes retain DPO selection, interpolation and caller ownership."""

import sys
import types
from copy import deepcopy
from importlib.util import find_spec

import pytest

if find_spec("omegaconf") is None:
    pytest.skip("Optional configuration integration requires omegaconf", allow_module_level=True)
from omegaconf import OmegaConf

from alphahebe.backends.verl.offline.off_policy import main_entry, normalize_training_namespace


def test_legacy_dpo_dispatch_never_falls_back_to_sft(monkeypatch):
    from alphahebe.backends.verl.runtime import provenance

    events = []
    monkeypatch.setattr(provenance, "verify_runtime", lambda: events.append("verified"))
    parent = types.ModuleType("verl.trainer.sft_trainer")
    parent.auto_set_device = lambda config: events.append("device")
    parent.run_sft = lambda config: pytest.fail("legacy DPO selected SFT")
    dpo = types.ModuleType("alphahebe.backends.verl.offline.dpo")
    dpo.run_dpo = lambda config: events.append(config.alphahebe.dpo.beta)
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.setitem(sys.modules, dpo.__name__, dpo)
    config = OmegaConf.create(
        {
            "model": {"path": "fixture"},
            "data": {"train_files": ["fixture.parquet"]},
            "alphaapollo": {"off_policy_algo": "dpo", "dpo": {"beta": 0.2}},
        }
    )
    original = deepcopy(config)
    main_entry(config)
    assert events == ["verified", "device", 0.2]
    assert config == original
    assert "alphahebe" not in config


def test_normalization_preserves_raw_interpolation_flags_and_other_fields():
    config = OmegaConf.create(
        {
            "beta": 0.3,
            "alphaapollo": {
                "off_policy_algo": "dpo",
                "dpo": {"beta": "${beta}"},
                "keep": {"value": 9},
            },
            "readback": "${alphaapollo.dpo.beta}",
        }
    )
    OmegaConf.set_struct(config, True)
    OmegaConf.set_readonly(config, True)
    before = OmegaConf.to_container(config, resolve=False)
    normalized = normalize_training_namespace(config)
    assert normalized.alphahebe.dpo.beta == normalized.readback == 0.3
    assert OmegaConf.to_container(normalized.alphaapollo, resolve=False)["dpo"]["beta"] == "${beta}"
    assert (
        OmegaConf.to_container(normalized.alphahebe, resolve=False)["dpo"] == "${alphaapollo.dpo}"
    )
    assert normalized.alphaapollo.keep.value == 9
    assert OmegaConf.is_readonly(normalized) is True
    assert OmegaConf.is_struct(normalized) is True
    assert OmegaConf.to_container(config, resolve=False) == before


@pytest.mark.parametrize(
    "key, old, new", [("off_policy_algo", "dpo", "sft"), ("dpo", {"beta": 0.1}, {"beta": 0.2})]
)
def test_conflicting_namespaces_fail_before_trainer_import(key, old, new):
    config = OmegaConf.create({"alphaapollo": {key: old}, "alphahebe": {key: new}})
    with pytest.raises(ValueError, match="conflicting"):
        normalize_training_namespace(config)


def test_equal_duplicate_values_have_one_canonical_omegaconf_owner():
    config = OmegaConf.create(
        {"alphaapollo": {"dpo": {"beta": 0.1}}, "alphahebe": {"dpo": {"beta": 0.1}, "other": True}}
    )
    normalized = normalize_training_namespace(config)
    normalized.alphahebe.dpo.beta = 0.7
    assert normalized.alphaapollo.dpo.beta == 0.7
    assert normalized.alphahebe.other is True
    assert config.alphaapollo.dpo.beta == 0.1


def test_relative_interpolations_keep_original_scope_across_all_three_entries():
    config = OmegaConf.create(
        {
            "alphaapollo": {
                "desired_algo": "dpo",
                "desired_beta": 0.7,
                "off_policy_algo": "${.desired_algo}",
                "dpo": {
                    "beta": "${..desired_beta}",
                    "nested": {"beta": "${oc.select:missing,${...desired_beta}}"},
                },
            },
            "alphahebe": {"desired_algo": "sft", "desired_beta": 0.1},
        }
    )
    before = OmegaConf.to_container(config, resolve=False)
    normalized = config
    for _ in range(3):  # Dispatcher, run_dpo and build_dpo_trainer all normalize.
        normalized = normalize_training_namespace(normalized)
        assert normalized.alphahebe.off_policy_algo == "dpo"
        assert normalized.alphahebe.dpo.beta == 0.7
        assert normalized.alphahebe.dpo.nested.beta == 0.7
        assert OmegaConf.to_container(normalized.alphahebe, resolve=False)["dpo"] == (
            "${alphaapollo.dpo}"
        )
    normalized.alphaapollo.desired_beta = 0.8
    assert normalized.alphahebe.dpo.beta == normalized.alphahebe.dpo.nested.beta == 0.8
    normalized.alphahebe.dpo.beta = 0.9
    assert normalized.alphaapollo.dpo.beta == 0.9
    assert OmegaConf.to_container(config, resolve=False) == before

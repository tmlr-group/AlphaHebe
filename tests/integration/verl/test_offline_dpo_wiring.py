"""Owned recipe and native dispatch contracts, without allocating trainer workers."""

from __future__ import annotations

import subprocess
import sys
from importlib.resources import files
from types import ModuleType

import pytest
import yaml

pytest.importorskip("hydra", reason="optional native-training configuration contract")

from alphahebe.backends.verl.offline import off_policy
from alphahebe.backends.verl.runtime import provenance


def _native_module(monkeypatch):
    calls = []
    monkeypatch.setattr(provenance, "verify_runtime", lambda: calls.append(("verified", None)))
    trainer = ModuleType("verl.trainer.sft_trainer")
    trainer.auto_set_device = lambda config: calls.append(("device", config))
    trainer.run_sft = lambda config: calls.append(("sft", config))
    monkeypatch.setitem(sys.modules, "verl.trainer.sft_trainer", trainer)
    return calls


def test_default_dispatch_uses_native_sft_and_device_selection(monkeypatch):
    calls = _native_module(monkeypatch)
    config = {"model": {"path": "/model"}, "data": {"train_files": "/data"}}

    off_policy.main_entry(config)

    assert calls == [("verified", None), ("device", config), ("sft", config)]


def test_dpo_dispatch_uses_the_owned_objective(monkeypatch):
    calls = _native_module(monkeypatch)
    module = ModuleType("alphahebe.backends.verl.offline.dpo")
    module.run_dpo = lambda config: calls.append(("dpo", config))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    config = {
        "alphahebe": {"off_policy_algo": "dpo"},
        "model": {"path": "/model"},
        "data": {"train_files": ["/first", "/second"]},
    }

    off_policy.main_entry(config)

    assert calls == [("verified", None), ("device", config), ("dpo", config)]


def test_unsupported_algorithm_fails_before_optional_engine_imports():
    script = """
import importlib.abc
import sys
from alphahebe.backends.verl.offline.off_policy import main_entry
class NoEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'verl', 'ray', 'alphaapollo'}:
            raise AssertionError('unsupported recipe imported engine: ' + fullname)
sys.meta_path.insert(0, NoEngine())
try:
    main_entry({'alphahebe': {'off_policy_algo': 'unknown'}})
except ValueError as error:
    assert 'Unsupported off-policy algorithm' in str(error)
else:
    raise AssertionError('unsupported algorithm accepted')
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


def test_dpo_recipe_has_caller_owned_paths_and_atomic_pair_contract():
    recipe = yaml.safe_load(
        files("alphahebe.backends.verl").joinpath("configs/dpo.yaml").read_text()
    )
    assert recipe["alphahebe"]["off_policy_algo"] == "dpo"
    assert recipe["alphahebe"]["dpo"]["loss_type"] == "sigmoid"
    assert recipe["data"]["train_files"] is None
    assert recipe["model"]["path"] is None
    assert recipe["data"]["use_dynamic_bsz"] is False
    assert recipe["data"]["micro_batch_size_per_gpu"] % 2 == 0
    assert recipe["data"]["pad_mode"] == "no_padding"
    assert recipe["data"]["truncation"] == "error"
    assert recipe["data"]["require_reference_logps"] is True
    assert recipe["data"]["validate_reference_metadata"] is True
    assert recipe["data"]["custom_cls"] == {
        "path": "pkg://alphahebe.backends.verl.offline.preference_dataset",
        "name": "PairedPreferenceDataset",
    }


def test_composed_dpo_recipe_does_not_retain_upstream_model_or_dataset_defaults(monkeypatch):
    pytest.importorskip("verl", reason="native recipe composition needs the pinned config package")
    from hydra import compose, initialize_config_module

    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="dpo")
        assert config.model.path is None
        assert config.data.train_files is None
        configured = compose(
            config_name="dpo",
            overrides=["model.path=/model", "data.train_files=[/first,/second]"],
        )
    calls = _native_module(monkeypatch)
    module = ModuleType("alphahebe.backends.verl.offline.dpo")
    module.run_dpo = lambda value: calls.append(("dpo", value))
    monkeypatch.setitem(sys.modules, module.__name__, module)
    off_policy.main_entry(configured)
    assert calls == [("verified", None), ("device", configured), ("dpo", configured)]


@pytest.mark.parametrize("model", [None, {}, {"path": None}, {"path": " "}])
def test_missing_model_input_fails_before_trainer_import(model, monkeypatch):
    calls = _native_module(monkeypatch)
    with pytest.raises(ValueError, match=r"model\.path"):
        off_policy.main_entry({"model": model, "data": {"train_files": "/data"}})
    assert calls == []


@pytest.mark.parametrize("files", [None, "", "  ", [], [""], ["/one", None], 2])
def test_missing_training_input_fails_before_trainer_import(files, monkeypatch):
    calls = _native_module(monkeypatch)
    with pytest.raises(ValueError, match=r"data\.train_files"):
        off_policy.main_entry({"model": {"path": "/model"}, "data": {"train_files": files}})
    assert calls == []

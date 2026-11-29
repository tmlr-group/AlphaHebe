"""Method semantics, optional engines and supported historical module identities."""

import importlib
import pickle
import runpy
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

import alphahebe


def test_method_contracts_and_cold_backend_entrypoints_need_no_training_provider():
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]);\n"
            + """
import importlib, importlib.abc
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'torch', 'numpy', 'verl', 'ray', 'megatron', 'transformers',
            'alphadiana', 'alphaapollo'
        }:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
for module in [
    'alphahebe.optimization.methods.model.sft.selection',
    'alphahebe.optimization.methods.model.grpo.advantages',
    'alphahebe.optimization.methods.model.grpo.evidence',
    'alphahebe.optimization.methods.model.sft.selection',
    'alphahebe.optimization.methods.model.grpo.advantages',
    'alphahebe.optimization.methods.model.grpo.evidence',
    'alphahebe.backends.verl.on_policy.hf_training',
    'alphahebe.backends.verl.rollouts.rollout_tensors',
    'alphahebe.backends.verl.offline.sft',
]:
    importlib.import_module(module)
from alphahebe.backends.verl.on_policy.hf_training import HF_TRAINING_API_VERSION
assert HF_TRAINING_API_VERSION == 1
""",
            root,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "retired",
    [
        "search.model.selection",
        "integrations.verl.grpo_rows",
        "integrations.verl.grpo_evidence",
        "integrations.verl.hf_training",
        "integrations.verl.sft",
        "integrations.verl.export_precision",
        "integrations.verl.lora_export",
    ],
)
def test_retired_training_modules_fail_without_dispatch(retired):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("alphahebe." + retired)


def test_canonical_sft_pickle_preserves_the_exact_current_class():
    from alphahebe.optimization.methods.model.sft.selection import SFTSelection

    assert (
        pickle.loads(b"calphahebe.optimization.methods.model.sft.selection\nSFTSelection\n.")
        is SFTSelection
    )
    selection = SFTSelection("all_valid")
    assert pickle.loads(pickle.dumps(selection)) == selection
    assert type(pickle.loads(pickle.dumps(selection))) is SFTSelection


def test_canonical_grpo_function_pickle_preserves_the_canonical_callable():
    from alphahebe.optimization.methods.model.grpo.advantages import episode_advantages

    assert pickle.loads(
        b"calphahebe.optimization.methods.model.grpo.advantages\nepisode_advantages\n."
    ) is (episode_advantages)


@pytest.mark.parametrize("leaf", ["sft", "prepare_dpo_reference", "grpo", "job_worker"])
def test_removed_commands_fail_before_loading_a_training_runtime(leaf):
    with pytest.raises(ImportError):
        runpy.run_module("alphahebe.integrations.verl." + leaf, run_name="__main__")


def test_config_package_remains_an_explicit_resource_contract():
    package = files("alphahebe.backends.verl.configs")
    for recipe in ("sft", "grpo", "dpo", "hf_grpo"):
        text = package.joinpath(recipe + ".yaml").read_text()
        assert "pkg://verl.trainer.config" in text
    assert (
        "pkg://alphahebe.backends.verl.offline.preference_dataset"
        in package.joinpath("dpo.yaml").read_text()
    )

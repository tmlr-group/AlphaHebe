"""Method semantics, optional engines and supported historical module identities."""

import importlib
import json
import pickle
import runpy
import signal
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
    'alphahebe.model_opt_methods.sft.selection',
    'alphahebe.model_opt_methods.grpo.advantages',
    'alphahebe.model_opt_methods.grpo.evidence',
    'alphahebe.search.model.selection',
    'alphahebe.integrations.verl.grpo_rows',
    'alphahebe.integrations.verl.grpo_evidence',
    'alphahebe.backends.verl.hf_training',
    'alphahebe.backends.verl.sft',
]:
    importlib.import_module(module)
from alphahebe.backends.verl.hf_training import HF_TRAINING_API_VERSION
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
    ("historical", "canonical"),
    [
        ("search.model.selection", "model_opt_methods.sft.selection"),
        ("integrations.verl.grpo_rows", "model_opt_methods.grpo.advantages"),
        ("integrations.verl.grpo_evidence", "model_opt_methods.grpo.evidence"),
        ("integrations.verl.hf_training", "backends.verl.hf_training"),
        ("integrations.verl.sft", "backends.verl.sft"),
        ("integrations.verl.export_precision", "backends.verl.export_precision"),
        ("integrations.verl.lora_export", "backends.verl.lora_export"),
    ],
)
def test_historical_imports_and_monkeypatches_share_one_module(historical, canonical, monkeypatch):
    old = importlib.import_module("alphahebe." + historical)
    new = importlib.import_module("alphahebe." + canonical)
    assert old is new
    marker = object()
    monkeypatch.setattr(old, "_ownership_probe", marker, raising=False)
    assert new._ownership_probe is marker


def test_historical_sft_pickle_preserves_the_exact_current_class():
    from alphahebe.model_opt_methods.sft.selection import SFTSelection

    assert pickle.loads(b"calphahebe.search.model.selection\nSFTSelection\n.") is SFTSelection
    selection = SFTSelection("all_valid")
    assert pickle.loads(pickle.dumps(selection)) == selection
    assert type(pickle.loads(pickle.dumps(selection))) is SFTSelection


def test_historical_grpo_function_pickle_preserves_the_canonical_callable():
    from alphahebe.model_opt_methods.grpo.advantages import episode_advantages

    assert pickle.loads(b"calphahebe.integrations.verl.grpo_rows\nepisode_advantages\n.") is (
        episode_advantages
    )


@pytest.mark.parametrize("leaf", ["sft", "prepare_dpo_reference", "grpo", "job_worker"])
def test_historical_module_commands_delegate_once_without_changing_arguments(
    leaf, monkeypatch, tmp_path
):
    canonical = importlib.import_module("alphahebe.backends.verl." + leaf)
    legacy = files("alphahebe.integrations.verl").joinpath(leaf + ".py")
    payload = {"bounded_fixture": True}
    request = tmp_path / "request.json"
    request.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", [str(legacy), str(request)])
    events = []
    if leaf in {"sft", "prepare_dpo_reference"}:
        monkeypatch.setattr(canonical, "main", lambda: events.append(tuple(sys.argv)))
    else:
        name = "run_request" if leaf == "grpo" else "run_job"
        monkeypatch.setattr(canonical, name, lambda body: events.append(body))
    if leaf == "job_worker":
        monkeypatch.setattr(signal, "signal", lambda *args: events.append(args))
    runpy.run_path(str(legacy), run_name="__main__")
    if leaf == "job_worker":
        assert events.pop(0) == (signal.SIGTERM, canonical._cancel)
    assert events == [tuple(sys.argv) if leaf in {"sft", "prepare_dpo_reference"} else payload]


def test_config_package_remains_an_explicit_resource_contract():
    package = files("alphahebe.integrations.verl.configs")
    for recipe in ("sft", "grpo", "dpo", "hf_grpo"):
        text = package.joinpath(recipe + ".yaml").read_text()
        assert "pkg://verl.trainer.config" in text
    assert (
        "pkg://alphahebe.backends.verl.preference_dataset"
        in package.joinpath("dpo.yaml").read_text()
    )

"""Method semantics, framework adaptation and historical imports share one owner."""

import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import alphahebe


def isolated(code):
    # Preserve the actual imported provider origin, whether source or a wheel.
    # This does not discover another checkout or override a selected provider.
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]);\n" + code,
            root,
        ],
        check=True,
        timeout=15,
    )


def test_cold_method_and_backend_packages_do_not_load_training_or_business_providers():
    code = """
import importlib.abc, sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'verl', 'ray', 'alphadiana', 'alphaapollo'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
import alphahebe.model_opt_methods
import alphahebe.model_opt_methods.dpo
import alphahebe.backends
import alphahebe.backends.verl
from alphahebe.backends.verl import off_policy, provenance
from alphahebe.integrations.verl import off_policy as historical
assert historical is off_policy
assert off_policy.OFF_POLICY_TRAINING_API_VERSION == 1
"""
    isolated(code)


@pytest.mark.parametrize("leaf", ["off_policy", "provenance", "dpo", "preference_dataset"])
def test_legacy_leaf_is_the_exact_backend_module(leaf):
    if leaf in {"dpo", "preference_dataset"}:
        pytest.importorskip("torch")
    if leaf == "preference_dataset":
        pytest.importorskip("verl")
    canonical = importlib.import_module("alphahebe.backends.verl." + leaf)
    historical = importlib.import_module("alphahebe.integrations.verl." + leaf)
    assert canonical is historical
    for name in getattr(canonical, "__all__", ()):
        assert getattr(historical, name) is getattr(canonical, name)


def test_objective_math_and_historical_pickle_resolve_without_verl():
    pytest.importorskip("torch")
    from alphahebe.backends.verl import dpo as backend
    from alphahebe.model_opt_methods.dpo import objective

    assert backend.sequence_logps is objective.sequence_logps
    assert backend.sigmoid_dpo_losses is objective.sigmoid_dpo_losses
    assert objective.__package__ == "alphahebe.model_opt_methods.dpo"
    assert pickle.loads(b"calphahebe.integrations.verl.dpo\nsigmoid_dpo_losses\n.") is (
        objective.sigmoid_dpo_losses
    )
    # Selecting the loss method itself never allocates the optional framework.
    isolated("""
import importlib.abc, sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'verl', 'ray', 'alphadiana', 'alphaapollo'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.model_opt_methods.dpo import objective
from alphahebe.backends.verl import dpo
assert dpo.sigmoid_dpo_losses is objective.sigmoid_dpo_losses
assert not any(name == 'verl' or name.startswith('verl.') for name in sys.modules)
""")


def test_preference_contract_and_dataset_historical_pickle_have_distinct_owners():
    pytest.importorskip("torch")
    pytest.importorskip("verl")
    from alphahebe.backends.verl import preference_dataset as backend
    from alphahebe.model_opt_methods.dpo import data

    for name in (
        "reference_model_identity",
        "tokenizer_fingerprint",
        "preference_dataset_fingerprint",
        "build_reference_metadata",
    ):
        assert getattr(backend, name) is getattr(data, name)
    assert (
        pickle.loads(b"calphahebe.integrations.verl.preference_dataset\nPairedPreferenceDataset\n.")
        is backend.PairedPreferenceDataset
    )
    assert (
        backend.PairedPreferenceDataset.__module__ == "alphahebe.backends.verl.preference_dataset"
    )


def test_canonical_provenance_reads_the_packaged_pin():
    import json
    from importlib.resources import files

    from alphahebe.backends.verl import provenance

    assert provenance.__package__ == "alphahebe.backends.verl"
    pins = json.loads(files(provenance.__package__).joinpath("pin.json").read_text())
    assert set(pins) == {"verl"}
    assert len(pins["verl"]) == 40

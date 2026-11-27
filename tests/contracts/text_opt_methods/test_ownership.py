"""Canonical text-method ownership preserves supported historical import objects."""

from __future__ import annotations

import importlib
import pickle
import subprocess
import sys

import pytest

_LEAVES = (
    "capabilities",
    "registry",
    "aflow.contracts",
    "aflow.optimizer",
    "aflow.runtime",
    "aflow.search",
    "aflow.upstream",
    "gepa.engine",
    "gepa.workflow",
    "gepa.reflection.combee",
    "gepa.reflection.controller",
    "gepa.reflection.sampling",
    "meta_harness.archive",
    "meta_harness.contracts",
    "meta_harness.optimizer",
    "skillopt.optimizer",
    "skillopt.prompts",
)


@pytest.mark.parametrize("name", _LEAVES)
def test_method_leaf_is_owned_by_its_canonical_module(name: str) -> None:
    module = importlib.import_module("alphahebe.optimization.methods.text." + name)
    assert module.__name__ == "alphahebe.optimization.methods.text." + name
    assert module.__spec__.origin.replace("\\", "/").endswith(
        "optimization/methods/text/" + name.replace(".", "/") + ".py"
    )


def test_textgrad_optional_leaf_has_the_canonical_owner_when_installed() -> None:
    pytest.importorskip("textgrad")
    owner = importlib.import_module("alphahebe.optimization.methods.text.textgrad.optimizer")
    assert owner.__name__ == "alphahebe.optimization.methods.text.textgrad.optimizer"
    assert owner.__spec__.origin.endswith("optimization/methods/text/textgrad/optimizer.py")


def test_gepa_provenance_has_one_shared_provider_owner() -> None:
    from alphahebe.integrations.providers import gepa_provenance
    from alphahebe.optimization.lifecycle.selection import _policy_backend

    assert _policy_backend.backend_identity is gepa_provenance.backend_identity
    assert _policy_backend.PIN == gepa_provenance.PIN
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("alphahebe.optimization.methods.text.gepa.provenance")


def test_canonical_method_pickles_round_trip_and_retired_pickles_refuse() -> None:
    from alphahebe.optimization.methods.text.capabilities import OptimizerCapabilities
    from alphahebe.optimization.methods.text.registry import OptimizerSpec
    from alphahebe.workflows.optimize_anything import OptimizeAnythingRequest

    objects = (
        OptimizerCapabilities(frozenset({"prompt"}), frozenset({"text/plain"})),
        OptimizerSpec(
            "external",
            "external:method",
            OptimizerCapabilities(frozenset({"prompt"}), frozenset({"text/plain"})),
        ),
        OptimizeAnythingRequest("seed", "objective", "gepa", 1),
    )
    for original in objects:
        payload = pickle.dumps(original, protocol=0)
        restored = pickle.loads(payload)
        assert type(restored) is type(original) and restored == original
        retired = payload.replace(
            b"alphahebe.optimization.methods.text", b"alphahebe.methods"
        ).replace(
            b"alphahebe.workflows.optimize_anything",
            b"alphahebe.methods.frontends.optimize_anything",
        )
        assert retired != payload
        with pytest.raises(ModuleNotFoundError):
            pickle.loads(retired)


def test_method_global_is_used_by_the_actual_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical = importlib.import_module("alphahebe.optimization.methods.text.meta_harness.archive")
    sentinel = object()
    monkeypatch.setattr(canonical, "ProposalRequest", sentinel)
    assert canonical.ProposalRequest is sentinel
    assert canonical.SourceArchive.request.__globals__["ProposalRequest"] is sentinel
    optimizer = importlib.import_module(
        "alphahebe.optimization.methods.text.meta_harness.optimizer"
    )
    assert (
        optimizer.MetaHarnessOptimizer.optimize.__globals__["SourceArchive"]
        is canonical.SourceArchive
    )


def test_cold_package_exports_resolve_to_the_canonical_implementation() -> None:
    code = """
from alphahebe.optimization.methods.text.aflow import AFlowWorkflowOptimizer
from alphahebe.optimization.methods.text.aflow import optimizer
assert AFlowWorkflowOptimizer is optimizer.AFlowWorkflowOptimizer
from alphahebe.workflows.optimize_anything import OptimizeAnythingRequest
assert OptimizeAnythingRequest.__module__ == 'alphahebe.workflows.optimize_anything'
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr


def test_registry_and_frontend_import_without_optional_algorithms_or_business_providers() -> None:
    code = """
import importlib.abc, sys
class RefuseOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'alphadiana', 'alphaapollo', 'gepa', 'textgrad',
                                     'skillopt', 'torch', 'ray', 'verl', 'megatron'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RefuseOptional())
from alphahebe.optimization.methods.text import builtin_optimizer_specs
assert all(
    s.loader.startswith('alphahebe.optimization.methods.text.')
    for s in builtin_optimizer_specs()
)
assert 'alphahebe.workflows.optimize_anything' not in sys.modules
from alphahebe.workflows.optimize_anything import OptimizeAnythingRequest
assert OptimizeAnythingRequest.__module__ == "alphahebe.workflows.optimize_anything"
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr

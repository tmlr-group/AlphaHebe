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
    "gepa.provenance",
    "gepa.workflow",
    "gepa.reflection.combee",
    "gepa.reflection.controller",
    "gepa.reflection.sampling",
    "meta_harness.contracts",
    "meta_harness.optimizer",
    "skillopt.optimizer",
    "skillopt.prompts",
)


@pytest.mark.parametrize("name", _LEAVES)
def test_supported_leaf_modules_share_canonical_identity(name: str) -> None:
    legacy = importlib.import_module("alphahebe.methods." + name)
    canonical = importlib.import_module("alphahebe.text_opt_methods." + name)
    assert legacy is canonical
    assert legacy.__name__ == "alphahebe.text_opt_methods." + name


def test_textgrad_optional_leaf_shares_identity_when_installed() -> None:
    pytest.importorskip("textgrad")
    legacy = importlib.import_module("alphahebe.methods.textgrad.optimizer")
    canonical = importlib.import_module("alphahebe.text_opt_methods.textgrad.optimizer")
    assert legacy is canonical


def test_supported_method_and_frontend_classes_unpickle_from_historical_paths() -> None:
    from alphahebe.text_opt_methods.capabilities import OptimizerCapabilities
    from alphahebe.text_opt_methods.registry import OptimizerSpec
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
        historical = payload.replace(b"alphahebe.text_opt_methods", b"alphahebe.methods")
        historical = historical.replace(
            b"alphahebe.workflows.optimize_anything",
            b"alphahebe.methods.frontends.optimize_anything",
        )
        assert historical != payload
        restored = pickle.loads(historical)
        assert type(restored) is type(original)
        assert restored == original


def test_legacy_monkeypatch_changes_the_actual_method_global(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy = importlib.import_module("alphahebe.methods.meta_harness.optimizer")
    canonical = importlib.import_module("alphahebe.text_opt_methods.meta_harness.optimizer")
    sentinel = object()
    monkeypatch.setattr(legacy, "ProposalRequest", sentinel)
    assert canonical.ProposalRequest is sentinel
    assert canonical.MetaHarnessOptimizer.optimize.__globals__["ProposalRequest"] is sentinel


@pytest.mark.parametrize("legacy_first", [True, False])
def test_cold_import_order_never_creates_duplicate_implementations(legacy_first: bool) -> None:
    code = f"""
import importlib
names = ['alphahebe.methods.aflow.optimizer', 'alphahebe.text_opt_methods.aflow.optimizer']
if not {legacy_first!r}:
    names.reverse()
first, second = (importlib.import_module(name) for name in names)
assert first is second
from alphahebe.methods.aflow import AFlowWorkflowOptimizer as legacy
from alphahebe.text_opt_methods.aflow import AFlowWorkflowOptimizer as canonical
assert legacy is canonical is first.AFlowWorkflowOptimizer
old = importlib.import_module('alphahebe.methods.frontends.optimize_anything')
new = importlib.import_module('alphahebe.workflows.optimize_anything')
assert old is new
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
from alphahebe.text_opt_methods import builtin_optimizer_specs
assert all(s.loader.startswith('alphahebe.text_opt_methods.') for s in builtin_optimizer_specs())
assert 'alphahebe.workflows.optimize_anything' not in sys.modules
from alphahebe.workflows.optimize_anything import OptimizeAnythingRequest
from alphahebe.methods import OptimizeAnythingRequest as legacy
assert legacy is OptimizeAnythingRequest
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stderr

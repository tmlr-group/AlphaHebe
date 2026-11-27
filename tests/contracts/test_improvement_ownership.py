"""Stable records and cold runtime protocols across improvement owner boundaries."""

import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import alphahebe


@pytest.mark.parametrize(
    "owner",
    [
        "optimization.lifecycle.contracts.improvement",
        "optimization.lifecycle.contracts.serialization",
        "optimization.lifecycle.admission",
        "workflows.improvement",
    ],
)
def test_canonical_owners_are_real_modules(owner):
    module = importlib.import_module("alphahebe." + owner)
    assert module.__name__ == "alphahebe." + owner
    assert Path(module.__file__).as_posix().endswith(owner.replace(".", "/") + ".py")


@pytest.mark.parametrize("name", ["ToolClient", "ImproverRuntime", "TurnResult"])
def test_runtime_contract_pickle_resolves_to_neutral_owner(name):
    from alphahebe.optimization.lifecycle.contracts import runtime as decision
    from alphahebe.workflows import improvement

    value = getattr(decision, name)
    assert getattr(improvement, name) is value
    assert pickle.loads(f"calphahebe.workflows.improvement\n{name}\n.".encode()) is value
    if name == "TurnResult":
        result = value('{"action":"stop"}')
        assert pickle.loads(pickle.dumps(result)) == result


def test_plan_class_and_wire_schema_remain_exact():
    from alphahebe.optimization.lifecycle.contracts.improvement import (
        IMPROVER_CONTRACT_SCHEMA,
        ImprovementPlan,
    )

    assert (
        pickle.loads(b"calphahebe.optimization.lifecycle.contracts.improvement\nImprovementPlan\n.")
        is ImprovementPlan
    )
    assert IMPROVER_CONTRACT_SCHEMA == "alphahebe.improver-contract.v1"


def test_pi_decision_transports_do_not_import_workflow_or_training_owners():
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    example_root = str(Path(__file__).resolve().parents[2])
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
            'torch','ray','verl','megatron','alphaapollo','alphadiana'
        } or fullname.startswith(('alphahebe.workflows', 'alphahebe.improver')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.optimization.lifecycle.contracts.runtime import ToolClient, TurnResult
from alphahebe.integrations.improver import pi as local
from alphahebe.integrations.improver import local as local_improver
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerSession
assert 'examples' not in sys.modules
sys.path.append(sys.argv[2])
from tests.fixtures.legacy_examples.workflows._improver_demo import pi_podman
assert local_improver.ToolClient is pi_podman.ToolClient is ToolClient
assert local_improver.TurnResult is pi_podman.TurnResult is TurnResult
assert issubclass(local.PiSdkRuntime, local_improver.LocalImproverRuntime)
assert callable(ChatOptimizerSession)
from alphahebe.optimization.lifecycle.contracts import improvement as contracts, serialization
assert contracts.IMPROVER_CONTRACT_SCHEMA == 'alphahebe.improver-contract.v1'
""",
            root,
            example_root,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

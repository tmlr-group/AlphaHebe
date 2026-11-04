"""Stable records and cold runtime protocols across improvement owner boundaries."""

import importlib
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import alphahebe


@pytest.mark.parametrize(
    ("historical", "canonical"),
    [
        ("contracts", "control.improvement.contracts"),
        ("serialization", "control.improvement.serialization"),
        ("tools", "control.improvement.tools"),
        ("session", "workflows.improvement"),
    ],
)
def test_historical_leaf_is_the_same_module(historical, canonical, monkeypatch):
    old = importlib.import_module("alphahebe.improver." + historical)
    new = importlib.import_module("alphahebe." + canonical)
    assert old is new
    marker = object()
    monkeypatch.setattr(old, "_ownership_probe", marker, raising=False)
    assert new._ownership_probe is marker


@pytest.mark.parametrize("name", ["ToolClient", "ImproverRuntime", "TurnResult"])
def test_historical_runtime_contract_pickle_resolves_to_neutral_owner(name):
    from alphahebe.search import decision
    from alphahebe.workflows import improvement

    value = getattr(decision, name)
    assert getattr(improvement, name) is value
    assert pickle.loads(f"calphahebe.improver.session\n{name}\n.".encode()) is value
    if name == "TurnResult":
        result = value('{"action":"stop"}')
        assert pickle.loads(pickle.dumps(result)) == result


def test_historical_plan_class_and_wire_schema_remain_exact():
    from alphahebe.control.improvement.contracts import (
        IMPROVER_CONTRACT_SCHEMA,
        ImprovementPlan,
    )

    assert pickle.loads(b"calphahebe.improver.contracts\nImprovementPlan\n.") is ImprovementPlan
    assert IMPROVER_CONTRACT_SCHEMA == "alphahebe.improver-contract.v1"


def test_pi_decision_transports_do_not_import_workflow_or_training_owners():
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
            'torch','ray','verl','megatron','alphaapollo','alphadiana'
        } or fullname.startswith(('alphahebe.workflows', 'alphahebe.improver')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.search.decision import ToolClient, TurnResult
from alphahebe.integrations.improver_pi import local, runner
assert local.ToolClient is runner.ToolClient is ToolClient
assert local.TurnResult is runner.TurnResult is TurnResult
from alphahebe.control.improvement import contracts, serialization
assert contracts.IMPROVER_CONTRACT_SCHEMA == 'alphahebe.improver-contract.v1'
""",
            root,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

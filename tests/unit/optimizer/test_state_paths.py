"""Explicit state projections preserve complete default reads and controller state."""

import copy

import pytest

from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig, BatchToolState
from alphahebe.optimization.lifecycle.selection.workflow import WorkflowSearch
from alphahebe.optimization.lifecycle.strategies import parse_features
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from tests.unit.optimizer.test_workflow import Files, ScriptedSession, Trials


@pytest.fixture(params=[False, True], ids=["envelope", "batch"])
def state(request):
    owner = AgentWorkflowOptimizer(
        features=parse_features(
            {
                "mutation": {"component_selection": "all", "rotate_cursor": request.param},
                "search": {
                    "parent_selection": "agent",
                    "frontier_reduction": not request.param,
                    "batch_sampling": "seeded-shuffle" if request.param else "complete",
                },
            }
        ),
        batch_config=BatchSearchConfig(("train",), ("selection",), 1, max_iterations=1)
        if request.param
        else None,
        session=ScriptedSession(lambda tools: None),
        artifact_adapter=Files(),
        objective="Exercise state queries without executing a target",
    )
    cls = BatchToolState if request.param else WorkflowSearch
    return cls(owner, {"prompt.txt": "baseline"}, TrialBudget(6), Trials())


def read_tool(state):
    return next(tool for tool in state.tools() if tool.name == "read_state")


def test_default_wire_format_and_explicit_projection(state):
    tool = read_tool(state)
    full = tool.handler({})
    assert set(full) == set(state._state({}))
    assert "values" not in full and "paths" not in full
    assert tool.parameters["required"] == []
    assert "paths" in tool.parameters["properties"]
    assert tool.strict_arguments
    paths = [["features"], ["candidates", "baseline", "status"], ["component_map"]]
    before = copy.deepcopy(state.rows)
    result = tool.handler({"paths": paths})
    assert result == {
        "values": [
            {"path": paths[0], "value": full["features"]},
            {"path": paths[1], "value": "proposed"},
            {"path": paths[2], "value": full["component_map"]},
        ]
    }
    result["values"][0]["value"]["mutation"]["instructions"] = "untrusted mutation"
    assert state.owner.features.identity == full["features"]
    assert state.rows == before and state.runner.trials_used == 0
    assert state.calls == 2  # Queries still consume the original tool-call budget.


def test_projection_uses_batch_override_and_json_array_indices(state):
    if isinstance(state, BatchToolState):
        paths = [["pending"], ["iteration"], ["batch_config", "train_ids", 0]]
        expected = [None, -1, "train"]
    else:
        paths = [["search_config", "score_weights", 0]]
        expected = [state.owner.search_config.identity["score_weights"][0]]
    result = read_tool(state).handler({"paths": paths})
    assert [item["value"] for item in result["values"]] == expected


@pytest.mark.parametrize(
    "paths",
    [
        None,
        [],
        [[]],
        "budget",
        [[True]],
        [[-1]],
        [[1.0]],
        [[{}]],
        [["unknown"]],
        [["candidates", "__class__"]],
        [["features", "choices", 99]],
        [["features", "choices", "0"]],
        [["selected", "value"]],
    ],
)
def test_invalid_paths_reject_without_state_mutation_or_measurement(state, paths):
    before = copy.deepcopy(state.rows)
    result = read_tool(state).handler({"paths": paths})
    assert result["status"] == "rejected"
    assert state.rows == before and state.runner.trials_used == 0
    assert state.selected is None and state.fatal is None


def test_projection_cannot_access_omitted_mutable_files_or_ambient_attributes(state):
    tool = read_tool(state)
    assert tool.handler({"paths": [["candidates", "baseline", "files"]]})["status"] == "rejected"
    assert tool.handler({"paths": [["owner"]]})["status"] == "rejected"
    # A failed path query does not prevent the authorized candidate read.
    candidate = next(t for t in state.tools() if t.name == "read_candidate")
    assert candidate.handler({"candidate_id": "baseline"})["files"] == {"prompt.txt": "baseline"}

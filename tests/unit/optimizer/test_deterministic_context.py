"""Regression tests for prompt-cache stability and evidence paging hysteresis."""

import hashlib
import re

import pytest

from alphahebe._internal import deterministic_json
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig, BatchToolState
from alphahebe.optimization.lifecycle.strategies import (
    EvidencePagingPolicy,
    EvidencePagingState,
    parse_features,
)
from alphahebe.optimization.methods.agent.workflow import (
    AgentWorkflowOptimizer,
    _continuation_prompt,
    _method_system_prompt,
)
from tests.fixtures.strategy import BatchTrials, Components


def _owner(*, page_size=2):
    features = parse_features(
        {
            "diagnosis": {
                "evidence_page_size": page_size,
                "evidence_page_char_budget": 20000,
                "evidence_page_shrink_after": 2,
                "evidence_page_grow_after": 5,
            },
            "search": {"parent_selection": "agent", "admission": "exploration"},
        }
    )
    return AgentWorkflowOptimizer(
        features=features,
        batch_config=BatchSearchConfig(tuple("012345"), ("selection",), 3, max_iterations=6),
        session=None,
        artifact_adapter=Components(),
        objective="Keep the provider cache prefix stable",
        termination_mode="controller",
    )


def _rendered_digest(owner, state):
    system_prompt = _method_system_prompt(owner)
    tool_result = {
        "score": 1.0,
        "scores": [0.1, 0.2, 0.30000000000000004],
        "nested": {"z": 0, "a": 2.0},
    }
    return hashlib.sha256(
        system_prompt.encode() + b"\0" + deterministic_json.bytes(tool_result)
    ).hexdigest()


def test_prompt_and_tool_serialization_are_sha_stable():
    state = {
        "pending": {"parent": "baseline"},
        "budget": {"trials_used": 2},
        "candidates": {"baseline": {"score": 1.0}},
        "diagnoses": {},
    }
    first = _rendered_digest(_owner(), state)
    second = _rendered_digest(_owner(), state)
    assert first == second
    assert deterministic_json.dumps({"b": 1.0, "a": 0.1}) == ('{"a":0.10000000000000001,"b":1.0}')
    with pytest.raises(ValueError, match="Out of range"):
        deterministic_json.dumps({"score": float("nan")})
    with pytest.raises(ValueError, match="Out of range"):
        deterministic_json.dumps({"score": float("inf")})


def test_tool_result_path_has_no_bare_json_dumps():
    from pathlib import Path

    source = (
        Path(__file__).parents[3] / "alphahebe" / "integrations" / "pi" / "session.py"
    ).read_text()
    assert re.search(r"(?<![A-Za-z0-9_])json\.dumps\(", source) is None
    assert "result = deterministic_json.normalize(result)" in source
    assert '{"type": "tool_result", "id": call_id, "name": name, "result": result}' in source


def test_deterministic_json_preserves_only_explicit_object_order():
    ordered = {"z": 0.1, "a": 1.0}
    payload = {"restored": ordered, "ordinary": dict(ordered)}
    assert deterministic_json.dumps(payload, preserve_key_order_for=[ordered]) == (
        '{"ordinary":{"a":1.0,"z":0.10000000000000001},'
        '"restored":{"z":0.10000000000000001,"a":1.0}}'
    )
    assert deterministic_json.dumps(payload) == (
        '{"ordinary":{"a":1.0,"z":0.10000000000000001},'
        '"restored":{"a":1.0,"z":0.10000000000000001}}'
    )


def test_evidence_paging_hysteresis_uses_consecutive_observations():
    policy = EvidencePagingPolicy(
        char_budget=100,
        shrink_fraction=0.2,
        shrink_after=2,
        grow_after=5,
    )
    state = EvidencePagingState(5, 5)

    state, action = policy.observe(state, 101)
    assert action is None and state.page_size == 5
    state, action = policy.observe(state, 101)
    assert action == "shrink" and state.page_size == 4

    for _ in range(4):
        state, action = policy.observe(state, 79)
        assert action is None and state.page_size == 4
    state, action = policy.observe(state, 79)
    assert action == "grow" and state.page_size == 5


def _state_row(index):
    return {
        "parent": "baseline",
        "status": "evaluated",
        "artifact_digest": f"{index:064x}",
        "score": float(index),
    }


def _diagnosis(index):
    return {
        "diagnosis_id": f"diagnosis-{index:04d}",
        "candidate_id": f"candidate-{index:04d}",
        "artifact_digest": f"{index:064x}",
        "evidence_ids": ["train/0"],
        "finding": "A measured failure.",
        "hypothesis": "The evidence suggests a bounded change.",
        "proposed_change": "Change one allowlisted component.",
        "validation_plan": "Measure the same frozen batch.",
    }


def test_six_turn_prompts_keep_a_byte_identical_prefix_and_three_calls_per_turn():
    owner = _owner()
    state = BatchToolState(
        owner,
        {"a": "seed", "b": "seed"},
        TrialBudget(20),
        BatchTrials(),
    )
    tools = {tool.name: tool.handler for tool in state.tools()}
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    prompts = []
    calls_per_turn = []

    for turn in range(6):
        state.pending = None
        tools["begin_parent_iteration"]({"parent_id": "baseline"})
        prompts.append(_continuation_prompt(owner.objective, state))
        start = state.calls
        tools["read_state"]({})
        tools["read_evidence_page"]({"candidate_id": "baseline", "start": 0})
        tools["read_evidence_page"]({"candidate_id": "baseline", "start": 1})
        calls_per_turn.append(state.calls - start)
        if turn < 5:
            state.rows[f"candidate-{turn + 1:04d}"] = _state_row(turn + 1)
            state.diagnoses[f"diagnosis-{turn + 1:04d}"] = _diagnosis(turn + 1)

    assert calls_per_turn == [3] * 6
    for previous, current in zip(prompts, prompts[1:], strict=False):
        common = 0
        for left, right in zip(previous, current, strict=True):
            if left != right:
                break
            common += 1
        assert common > len(owner.objective) + len("Continue the same controller-owned search.")
        assert previous[common:] != current[common:]


def test_paging_state_is_recorded_for_resume_audit():
    owner = _owner()
    state = BatchToolState(
        owner,
        {"a": "seed", "b": "seed"},
        TrialBudget(20),
        BatchTrials(),
    )
    record = state.record()
    assert record["evidence_paging"] == {
        "page_size": 2,
        "max_page_size": 2,
        "consecutive_over": 0,
        "consecutive_under": 0,
        "last_char_count": 0,
        "last_action": "initial",
    }

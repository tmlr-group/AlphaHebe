"""Native JSON reflection skips exhausted rounds without retrying invalid outputs."""

from __future__ import annotations

import json

import pytest

from alphahebe.optimization.methods.text.gepa.reflection.json_prompt import (
    JSON_INSTRUCTION,
    JSONPromptReflectionAbort,
    JSONPromptReflectionLM,
)

pytest.importorskip("gepa.proposer.reflective_mutation.reflection_lm")


class ReflectionModel:
    def __init__(self, raw, observation=None):
        self.raw = raw
        self.observation = {} if observation is None else observation
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.raw

    def last_batch_observations(self):
        return [self.observation]


def reflect(model):
    strategy = JSONPromptReflectionLM(model)
    strategy.bind_reflection_prompt_template(
        "OBJECTIVE\n<curr_param>\nPUBLIC FEEDBACK\n<side_info>"
    )
    candidate = {"current_candidate": "old prompt"}
    proposal, successor = strategy.reflect(
        candidate,
        {"current_candidate": [{"Input": "public task", "Feedback": "public failure"}]},
        ["current_candidate"],
    )
    assert candidate == {"current_candidate": "old prompt"}
    assert successor is strategy
    return strategy, proposal


def test_json_reflection_preserves_native_context_and_inner_markdown():
    replacement = "New instruction\n```cpp\nexample();\n```\nKeep this."
    model = ReflectionModel(json.dumps({"prompt": replacement}), {"physical_attempts": 1})
    strategy, proposal = reflect(model)
    assert proposal.new_texts == {"current_candidate": replacement}
    assert len(model.prompts) == 1
    prompt = model.prompts[0]
    assert all(text in prompt for text in ("OBJECTIVE", "old prompt", "public failure"))
    assert prompt.endswith(JSON_INSTRUCTION)
    assert strategy.diagnostics[0]["observations"][0]["physical_attempts"] == 1
    assert strategy.identity["contract"] == "unique_nonempty_prompt_json_v1"


def test_explicit_exhaustion_returns_native_empty_updates_not_empty_prompt():
    model = ReflectionModel(
        "",
        {
            "outcome": "no_proposal",
            "physical_attempts": 2,
            "attempts": [{"finish_reason": "length"}, {"finish_reason": "length"}],
        },
    )
    strategy, proposal = reflect(model)
    assert proposal.new_texts == {}
    assert strategy.diagnostics[0]["observations"][0]["outcome"] == "no_proposal"
    assert proposal.raw_lm_outputs == {"current_candidate": ""}
    assert len(model.prompts) == 1


def test_json_prompt_preserves_meaningful_leading_and_trailing_whitespace():
    replacement = "    indented_code();\n\nTrailing space matters.  \n"
    _, proposal = reflect(ReflectionModel(json.dumps({"prompt": replacement})))
    assert proposal.new_texts["current_candidate"] == replacement


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not JSON",
        '{"prompt":"a","prompt":"b"}',
        '{"prompt":""}',
        '{"prompt":"  "}',
        '{"prompt":null}',
        '{"prompt":"new", "other":"value"}',
        '[{"prompt":"new"}]',
        '```json\n{"prompt":"new"}\n```',
    ],
)
def test_invalid_json_is_rejected_once_without_becoming_a_proposal(raw):
    model = ReflectionModel(raw)
    strategy, proposal = reflect(model)
    assert proposal.new_texts == {}
    assert strategy.diagnostics[0]["observations"][0]["outcome"] == "no_proposal"
    assert len(model.prompts) == 1


def test_invalid_output_does_not_poison_next_stateless_reflection():
    model = ReflectionModel("bad JSON")
    strategy = JSONPromptReflectionLM(model)
    args = (
        {"current_candidate": "old"},
        {"current_candidate": [{"Feedback": "public"}]},
        ["current_candidate"],
    )
    assert strategy.reflect(*args)[0].new_texts == {}
    model.raw = '{"prompt":"new"}'
    assert strategy.reflect(*args)[0].new_texts == {"current_candidate": "new"}
    assert len(model.prompts) == 2
    assert model.prompts[0] == model.prompts[1]


@pytest.mark.parametrize("outcome", ["no_proposal", "failed"])
def test_inconsistent_outcome_is_not_accepted(outcome):
    model = ReflectionModel('{"prompt":"new"}', {"outcome": outcome})
    with pytest.raises(JSONPromptReflectionAbort):
        reflect(model)


def test_components_without_feedback_do_not_dispatch():
    model = ReflectionModel('{"prompt":"new"}')
    proposal, _ = JSONPromptReflectionLM(model).reflect(
        {"current_candidate": "old"}, {}, ["current_candidate"]
    )
    assert proposal.new_texts == {} and not model.prompts

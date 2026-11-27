"""Training batches fail closed before any backend can consume them."""

import json
from dataclasses import FrozenInstanceError, replace

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)


def policy():
    return PolicyIdentity("a" * 64, "b" * 64, "c" * 64)


def plan(**changes):
    return replace(SamplingPlan("round-0", policy(), ("task-a", "task-b"), 2, 8, 1.0, 0), **changes)


def samples():
    turn = TokenTurn((1, 2), (3, 4), (1, 1), (-0.3, -0.4))
    return tuple(
        TrainingSample("round-0", task, index, policy(), (turn,), float(index))
        for task in ("task-a", "task-b")
        for index in range(2)
    )


def test_complete_groups_are_order_independent():
    batch = TrainingBatch(plan(), tuple(reversed(samples())))
    batch.validate_for("grpo")
    batch.validate_for("sft")


def test_json_round_trip_revalidates_all_training_records():
    batch = TrainingBatch(plan(), samples())
    serialized = json.loads(json.dumps(batch.to_dict()))
    assert TrainingBatch.from_dict(serialized) == batch
    serialized["samples"][0]["policy"]["weights_digest"] = "f" * 64
    with pytest.raises(ValueError, match="policy"):
        TrainingBatch.from_dict(serialized)


def test_unknown_training_batch_schema_is_rejected():
    value = TrainingBatch(plan(), samples()).to_dict()
    value["schema"] = "unknown"
    with pytest.raises(ValueError, match="schema"):
        TrainingBatch.from_dict(value)


@pytest.mark.parametrize("field", ["weights_digest", "tokenizer_digest", "chat_template_digest"])
def test_changed_policy_component_is_rejected(field):
    changed = replace(samples()[0], policy=replace(policy(), **{field: "d" * 64}))
    with pytest.raises(ValueError, match="policy"):
        TrainingBatch(plan(), (changed, *samples()[1:]))


def test_stale_round_is_rejected():
    with pytest.raises(ValueError, match="round"):
        TrainingBatch(plan(round_id="round-1"), samples())


def test_missing_or_duplicate_samples_are_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        TrainingBatch(plan(), samples()[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        TrainingBatch(plan(), (*samples(), samples()[0]))


def test_wrong_task_and_index_are_rejected():
    for changed in (replace(samples()[0], task_id="wrong"), replace(samples()[0], sample_index=2)):
        with pytest.raises(ValueError, match="unexpected"):
            TrainingBatch(plan(), (changed, *samples()[1:]))


def test_sft_does_not_require_behavior_log_probs_but_grpo_does():
    records = tuple(
        replace(sample, turns=(replace(sample.turns[0], behavior_log_probs=None),))
        for sample in samples()
    )
    batch = TrainingBatch(plan(), records)
    batch.validate_for("sft")
    with pytest.raises(ValueError, match="log probabilities"):
        batch.validate_for("grpo")
    with pytest.raises(ValueError, match="algorithms"):
        batch.validate_for("dpo")


def test_singleton_groups_are_only_valid_for_sft():
    batch = TrainingBatch(plan(group_size=1), samples()[::2])
    batch.validate_for("sft")
    with pytest.raises(ValueError, match="two samples"):
        batch.validate_for("grpo")


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, "2"])
def test_group_size_requires_positive_integer(value):
    with pytest.raises(ValueError, match="group_size"):
        plan(group_size=value)


@pytest.mark.parametrize("value", [True, 0, -1, float("nan"), float("inf")])
def test_temperature_requires_positive_finite_number(value):
    with pytest.raises(ValueError, match="temperature"):
        plan(temperature=value)


@pytest.mark.parametrize(
    "changes",
    [
        {"prompt_token_ids": ()},
        {"response_token_ids": (-1, 2)},
        {"response_token_ids": (True, 2)},
        {"response_mask": (1,)},
        {"response_mask": (0, 0)},
        {"response_mask": (1, 2)},
        {"behavior_log_probs": (-0.1,)},
        {"behavior_log_probs": (float("nan"), -1.0)},
        {"behavior_log_probs": (0.1, -1.0)},
    ],
)
def test_invalid_token_alignment_or_probabilities_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(samples()[0].turns[0], **changes)


def test_response_token_limit_is_enforced():
    with pytest.raises(ValueError, match="token limit"):
        TrainingBatch(plan(max_new_tokens=1), samples())


def test_supplied_mutable_sequences_are_copied():
    prompt, response, mask, log_probs = [1], [2], [1], [-0.2]
    turn = TokenTurn(prompt, response, mask, log_probs)
    response.append(3)
    prompt.append(4)
    mask.append(0)
    log_probs.append(-0.3)
    assert turn == TokenTurn((1,), (2,), (1,), (-0.2,))
    with pytest.raises(FrozenInstanceError):
        turn.response_mask = (0,)


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_invalid_rewards_fail_before_training(value):
    with pytest.raises(ValueError, match="reward"):
        replace(samples()[0], reward=value)

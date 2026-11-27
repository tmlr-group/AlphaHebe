"""Training capture projection rejects incomplete, stale and non-native records."""

import json
from dataclasses import asdict

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.training.batch_sampling import project_training_batch
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TokenTurn


def plan():
    return SamplingPlan(
        "round-0", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 8, 1.0, 0
    )


def result():
    request = plan()
    return json.loads(
        json.dumps(
            {
                "manifest": {
                    "samples_independent": True,
                    "num_samples": 2,
                    "expected_task_ids": ["task"],
                },
                "records": [
                    {
                        "task_id": "task",
                        "sample_index": index,
                        "score": float(index),
                        "correct": index == 1,
                        "score_status": "valid_scored",
                        "ground_truth": "private-answer",
                        "rationale": "private-rationale",
                        "metadata": {
                            "hebe_training": {
                                "tokens_native": True,
                                "trajectory_complete": True,
                                "round_id": request.round_id,
                                "policy": asdict(request.policy),
                                "sampling_plan": asdict(request),
                                "turns": [asdict(TokenTurn((1, 2), (3,), (1,), (-0.3,)))],
                            }
                        },
                    }
                    for index in range(2)
                ],
            }
        )
    )


def test_json_roundtrip_preserves_plan_and_hides_private_evaluation_fields():
    batch = project_training_batch(plan(), result(), algorithm="grpo")
    assert [sample.reward for sample in batch.samples] == [0, 1]
    assert [sample.success for sample in batch.samples] == [False, True]
    serialized = json.dumps(asdict(batch))
    assert "private-answer" not in serialized and "private-rationale" not in serialized
    assert batch.samples[0].turns[0].response_token_ids == (3,)


@pytest.mark.parametrize("field", ["temperature", "seed", "max_new_tokens", "group_size"])
def test_ignored_sampling_settings_are_rejected(field):
    output = result()
    output["records"][0]["metadata"]["hebe_training"]["sampling_plan"][field] = 99
    with pytest.raises(ValueError, match="sampling settings"):
        project_training_batch(plan(), output, algorithm="grpo")


@pytest.mark.parametrize("key", ["hebe_training", "tokens_native"])
def test_plain_or_non_native_evaluation_is_not_trainable(key):
    output = result()
    if key == "hebe_training":
        output["records"][0]["metadata"].pop(key)
    else:
        output["records"][0]["metadata"]["hebe_training"].pop(key)
    with pytest.raises(ValueError, match="native"):
        project_training_batch(plan(), output, algorithm="grpo")


def test_cross_sample_memory_is_not_independent_group_sampling():
    output = result()
    output["manifest"]["samples_independent"] = False
    with pytest.raises(ValueError, match="independent"):
        project_training_batch(plan(), output, algorithm="grpo")


def test_missing_sample_is_not_replaced():
    output = result()
    output["records"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        project_training_batch(plan(), output, algorithm="grpo")


def test_actual_policy_must_match_requested_policy():
    output = result()
    output["records"][0]["metadata"]["hebe_training"]["policy"]["weights_digest"] = "d" * 64
    with pytest.raises(ValueError, match="policy"):
        project_training_batch(plan(), output, algorithm="grpo")


@pytest.mark.parametrize(
    "change",
    [
        {"score_status": "agent_error"},
        {"finish_reason": "timeout"},
        {"error": {"message": "failed"}},
    ],
)
def test_failure_cannot_be_used_even_if_it_has_tokens_and_a_score(change):
    output = result()
    output["records"][0].update(change)
    with pytest.raises(ValueError, match="completed"):
        project_training_batch(plan(), output, algorithm="sft")


def test_partial_capture_is_rejected():
    output = result()
    output["records"][0]["metadata"]["hebe_training"]["trajectory_complete"] = False
    with pytest.raises(ValueError, match="partial trajectory"):
        project_training_batch(plan(), output, algorithm="sft")


def test_success_comes_from_scorer_not_agent_claim():
    output = result()
    output["records"][0]["metadata"]["hebe_training"]["success"] = True
    batch = project_training_batch(plan(), output, algorithm="sft")
    assert batch.samples[0].success is False

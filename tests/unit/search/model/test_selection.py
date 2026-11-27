"""Constructed multi-turn trajectories test selection, not model quality."""

from dataclasses import replace

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def source():
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("task-a", "task-b"), 3, 4, 1.0, 0)
    turns = (TokenTurn((1, 2), (3,), (1,)), TokenTurn((1, 2, 3, 9), (4, 5), (1, 1)))
    return TrainingBatch(
        plan,
        tuple(
            TrainingSample("round", task, index, policy, turns, float(index), index == 2)
            for task in plan.task_ids
            for index in range(3)
        ),
    )


def test_success_selection_preserves_whole_trajectory_and_original_identity():
    batch = source()
    selected = SFTDataset(batch, SFTSelection("success_only"), "d" * 64)
    assert [(s.task_id, s.sample_index) for s in selected.samples] == [("task-a", 2), ("task-b", 2)]
    assert all(sample.turns == batch.samples[0].turns for sample in selected.samples)
    assert len(selected.decisions) == 6
    assert selected.manifest["selected_turn_count"] == 4
    assert SFTDataset.from_dict(selected.to_dict()) == selected
    # The selected subset must not masquerade as a complete sampling batch.
    with pytest.raises(ValueError, match="incomplete"):
        TrainingBatch(batch.plan, selected.samples)


def test_threshold_and_top_k_are_separate_and_deterministic():
    batch = source()
    config = SFTSelection("score_threshold", score_threshold=1, top_k_per_task=1)
    first = SFTDataset(batch, config, "d" * 64)
    second = SFTDataset(replace(batch, samples=tuple(reversed(batch.samples))), config, "d" * 64)
    assert first.decisions == second.decisions
    assert {item["reason"] for item in first.decisions} == {
        "selected",
        "below_score_threshold",
        "outside_top_k",
    }
    assert first.manifest["selected_digest"] == second.manifest["selected_digest"]


def test_top_k_tie_uses_original_sample_index_not_completion_order():
    batch = source()
    batch = replace(batch, samples=tuple(replace(s, reward=1.0) for s in reversed(batch.samples)))
    selected = SFTDataset(batch, SFTSelection("all_valid", top_k_per_task=1), "d" * 64)
    assert [sample.sample_index for sample in selected.samples] == [0, 0]


def test_all_valid_keeps_zero_score_and_false_success():
    selected = SFTDataset(source(), SFTSelection("all_valid"), "d" * 64)
    assert len(selected.samples) == 6
    assert selected.samples[0].reward == 0 and selected.samples[0].success is False


def test_missing_success_is_not_inferred_from_score():
    batch = source()
    batch = replace(batch, samples=tuple(replace(s, success=None) for s in batch.samples))
    with pytest.raises(ValueError, match="explicit scorer success"):
        SFTDataset(batch, SFTSelection("success_only"), "d" * 64)


def test_insufficient_retains_decisions_but_cannot_be_loaded_for_training():
    selected = SFTDataset(source(), SFTSelection("score_threshold", score_threshold=10), "d" * 64)
    assert selected.manifest["status"] == "insufficient"
    assert len(selected.manifest["decisions"]) == 6
    with pytest.raises(ValueError, match="insufficient"):
        SFTDataset.from_dict(selected.to_dict())


@pytest.mark.parametrize("policy", ["all_valid", "success_only", "score_threshold"])
def test_single_selected_trajectory_can_train_and_reload(policy):
    batch = source()
    batch = replace(
        batch,
        samples=tuple(
            replace(s, success=index == 0, reward=float(index == 0))
            for index, s in enumerate(batch.samples)
        ),
    )
    selection = SFTSelection(
        policy,
        score_threshold=1 if policy == "score_threshold" else None,
    )
    if policy == "all_valid":
        batch = TrainingBatch(
            replace(batch.plan, task_ids=("task-a",), group_size=1), (batch.samples[0],)
        )
    selected = SFTDataset(batch, selection, "d" * 64)
    assert len(selected.samples) == 1
    assert selected.manifest["status"] == "ready"
    selected.require_trainable()
    assert SFTDataset.from_dict(selected.to_dict()) == selected


def test_old_dataset_schema_requires_explicit_migration():
    data = SFTDataset(source(), SFTSelection("all_valid"), "d" * 64).to_dict()
    data["schema"] = "alphahebe.sft-dataset.v1"
    with pytest.raises(ValueError, match="frozen selected dataset"):
        SFTDataset.from_dict(data)


@pytest.mark.parametrize(
    "field", ["schema", "selected_digest", "source_batch_digest", "decisions", "selected_count"]
)
def test_tampered_manifest_rejected(field):
    data = SFTDataset(source(), SFTSelection("all_valid"), "d" * 64).to_dict()
    data["manifest"][field] = "tampered"
    with pytest.raises(ValueError, match="manifest differs"):
        SFTDataset.from_dict(data)


@pytest.mark.parametrize(
    "settings",
    [
        {"policy": "unknown"},
        {"policy": "score_threshold"},
        {"policy": "score_threshold", "score_threshold": float("nan")},
        {"policy": "all_valid", "score_threshold": 0},
        {"policy": "all_valid", "top_k_per_task": 0},
        {"policy": "all_valid", "on_insufficient": "all_valid"},
    ],
)
def test_invalid_config_fails_before_sampling(settings):
    with pytest.raises(ValueError):
        SFTSelection(**settings)


def test_raw_sampling_batch_cannot_skip_selection():
    with pytest.raises(ValueError, match="frozen selected dataset"):
        SFTDataset.from_dict(source().to_dict())

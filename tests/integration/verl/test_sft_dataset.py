"""Constructed native-token fixture verifies multi-turn response-only supervision."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.backends.verl.offline.sft_dataset import NativeTokenDataset
from alphahebe.optimization.lifecycle.contracts.sampling import (
    SamplingPlan,
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.methods.model.sft.selection import SFTDataset, SFTSelection


def test_only_selected_trajectories_and_response_tokens_are_supervised(tmp_path):
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("task",), 2, 4, 1.0, 0)
    # 9, 8 stand for environment observations. They are context on the second call.
    turns = (TokenTurn((1, 2), (3,), (1,)), TokenTurn((1, 2, 3, 9, 8), (4, 5), (1, 0)))
    good = TrainingSample("round", "task", 1, policy, turns, 1.0, True)
    bad = TrainingSample("round", "task", 0, policy, (TokenTurn((1,), (7,), (1,)),), 0.0, False)
    dataset = SFTDataset(TrainingBatch(plan, (bad, good)), SFTSelection("success_only"), "d" * 64)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset.to_dict()))
    config = SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=16)
    rows = NativeTokenDataset(str(path), list(range(10)), config)
    assert len(rows) == 2
    assert rows[0]["input_ids"].tolist() == [1, 2, 3]
    assert rows[0]["loss_mask"].tolist() == [0, 0, 1]
    assert rows[1]["input_ids"].tolist() == [1, 2, 3, 9, 8, 4, 5]
    assert rows[1]["loss_mask"].tolist() == [0, 0, 0, 0, 0, 1, 0]


def test_raw_batch_cannot_bypass_frozen_selection(tmp_path):
    path = tmp_path / "raw.json"
    path.write_text(
        json.dumps({"schema": "alphahebe.training-batch.v2", "plan": {}, "samples": []})
    )
    config = SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=16)
    with pytest.raises(ValueError, match="frozen selected dataset"):
        NativeTokenDataset(str(path), list(range(10)), config)


def test_processor_present_with_text_only_batch_is_accepted(tmp_path):
    # A multimodal checkpoint passes its processor to the hook; text-only
    # batches must still train under the native-token contract.
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("task",), 2, 4, 1.0, 0)
    turns = (TokenTurn((1, 2), (3,), (1,)),)
    good = TrainingSample("round", "task", 1, policy, turns, 1.0, True)
    bad = TrainingSample("round", "task", 0, policy, (TokenTurn((1,), (7,), (1,)),), 0.0, False)
    dataset = SFTDataset(TrainingBatch(plan, (bad, good)), SFTSelection("success_only"), "d" * 64)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset.to_dict()))
    config = SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=16)
    rows = NativeTokenDataset(str(path), list(range(10)), config, processor=object())
    assert len(rows) == 1
    assert rows[0]["loss_mask"].tolist() == [0, 0, 1]


def test_vision_tokens_in_a_turn_are_rejected(tmp_path):
    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("task",), 2, 4, 1.0, 0)
    turns = (TokenTurn((1, 9), (3,), (1,)),)  # 9 doubles as the image-pad token
    good = TrainingSample("round", "task", 1, policy, turns, 1.0, True)
    bad = TrainingSample("round", "task", 0, policy, (TokenTurn((1,), (7,), (1,)),), 0.0, False)
    dataset = SFTDataset(TrainingBatch(plan, (bad, good)), SFTSelection("success_only"), "d" * 64)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(dataset.to_dict()))
    config = SimpleNamespace(pad_mode="no_padding", truncation="error", max_length=16)

    class _Tokenizer(list):
        pass

    tokenizer = _Tokenizer(range(10))
    tokenizer.added_tokens_decoder = {9: "<|image_pad|>"}
    with pytest.raises(ValueError, match="image/video tokens"):
        NativeTokenDataset(str(path), tokenizer, config)

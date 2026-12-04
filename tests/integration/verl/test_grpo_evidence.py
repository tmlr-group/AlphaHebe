"""Boundary unit tests, not a substitute for the real Diana/Apollo numerical smoke."""

from types import SimpleNamespace

import pytest

from alphahebe.optimization.methods.model.grpo.evidence import record_training_boundary

torch = pytest.importorskip("torch", reason="optional model-training boundary tests require torch")
np = pytest.importorskip("numpy", reason="optional model-training evidence requires numpy")


@pytest.fixture
def boundary():
    tensors = {
        "response_mask": torch.tensor([[1, 0], [1, 0]]),
        "old_log_probs": torch.tensor([[-1.0, 0], [-1.0, 0]]),
        "rollout_log_probs": torch.tensor([[-1.0, 0], [-1.0, 0]]),
        "advantages": torch.tensor([[1.0, 0], [-1.0, 0]]),
        "token_level_rewards": torch.tensor([[1.0, 0], [0, 0]]),
        "prompts": torch.tensor([[2, 3], [2, 3]]),
        "responses": torch.tensor([[4, 0], [5, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 2], [0, 1, 2, 2]]),
    }
    expected = {"policy": {"weights_digest": "a" * 64}, "policy_publication": "step-1-sync-2"}
    metadata = {
        "hebe_policy": [dict(expected["policy"]) for _ in range(2)],
        "provenance": [{"weights_version": expected["policy_publication"]} for _ in range(2)],
        "uid": ["group", "group"],
    }
    return SimpleNamespace(batch=tensors, non_tensor_batch=metadata), expected


def test_persisted_numeric_capture_is_pickle_free(boundary, tmp_path):
    batch, expected = boundary
    path = tmp_path / "actual.npz"
    metrics = record_training_boundary(batch, expected, path)
    assert metrics["hebe/nonzero_advantage_tokens"] == 2
    assert metrics["hebe/max_rollout_old_logprob_error"] == 0
    with np.load(path, allow_pickle=False) as data:
        for key in batch.batch:
            assert np.array_equal(data[key], batch.batch[key].numpy())
        assert data["uid"].tolist() == ["group", "group"]


@pytest.mark.parametrize("field", ["old_log_probs", "rollout_log_probs", "advantages"])
def test_nonfinite_values_fail_before_record(boundary, tmp_path, field):
    batch, expected = boundary
    batch.batch[field][0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")
    assert not list(tmp_path.iterdir())


def test_wrong_actual_likelihood_is_rejected(boundary, tmp_path):
    batch, expected = boundary
    batch.batch["old_log_probs"][0, 0] += 0.1
    with pytest.raises(ValueError, match="disagreement"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")
    with np.load(tmp_path / "absent.npz", allow_pickle=False) as data:
        assert np.array_equal(data["old_log_probs"], batch.batch["old_log_probs"].numpy())


def test_replay_gate_retains_failing_natural_routing_control(boundary, tmp_path):
    batch, expected = boundary
    expected["rollout_routes"] = [{"call_id": "actual-native-call"}]
    batch.batch["unreplayed_log_probs"] = batch.batch["old_log_probs"].clone()
    batch.batch["unreplayed_log_probs"][0, 0] += 0.3
    path = tmp_path / "replayed.npz"
    metrics = record_training_boundary(batch, expected, path)
    assert metrics["hebe/strict_rollout_logprob_check_passed"] == 1
    assert metrics["hebe/route_conditioned_logprobs"] == 1
    assert metrics["hebe/max_unreplayed_rollout_error"] == pytest.approx(0.3)
    with np.load(path, allow_pickle=False) as data:
        assert data["unreplayed_log_probs"][0, 0] != data["old_log_probs"][0, 0]
    batch.batch["old_log_probs"][0, 0] += 0.1
    with pytest.raises(ValueError, match="disagreement"):
        record_training_boundary(batch, expected, tmp_path / "failed-replay.npz")


@pytest.mark.parametrize("field", ["hebe_policy", "provenance"])
def test_foreign_or_stale_identity_is_rejected(boundary, tmp_path, field):
    batch, expected = boundary
    batch.non_tensor_batch[field][0] = {"weights_digest": "wrong", "weights_version": "stale"}
    with pytest.raises(ValueError, match="foreign|stale"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")


def test_padding_cannot_receive_learning_signal(boundary, tmp_path):
    batch, expected = boundary
    batch.batch["advantages"][0, 1] = 1
    with pytest.raises(ValueError, match="masked"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")


def test_nonbinary_mask_rejected(boundary, tmp_path):
    batch, expected = boundary
    batch.batch["response_mask"][0, 0] = 2
    with pytest.raises(ValueError, match="binary"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")


def test_no_trainable_tokens_rejected(boundary, tmp_path):
    batch, expected = boundary
    batch.batch["response_mask"].zero_()
    with pytest.raises(ValueError, match="missing"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz")


def test_explicit_diagnostic_limit_preserves_actual_error(boundary, tmp_path):
    batch, expected = boundary
    batch.batch["old_log_probs"][0, 0] += 0.4625
    path = tmp_path / "diagnostic.npz"
    metrics = record_training_boundary(batch, expected, path, max_logprob_error=1.0)
    assert metrics["hebe/max_rollout_old_logprob_error"] == pytest.approx(0.4625)
    assert metrics["hebe/rollout_logprob_error_limit"] == 1.0
    assert metrics["hebe/strict_rollout_logprob_check_passed"] == 0
    with np.load(path, allow_pickle=False) as data:
        assert np.array_equal(data["old_log_probs"], batch.batch["old_log_probs"].numpy())


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf"), True])
def test_invalid_diagnostic_limit_rejected(boundary, tmp_path, limit):
    batch, expected = boundary
    with pytest.raises(ValueError, match="positive and finite"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz", max_logprob_error=limit)
    assert not list(tmp_path.iterdir())


def test_diagnostic_limit_does_not_bypass_identity(boundary, tmp_path):
    batch, expected = boundary
    batch.non_tensor_batch["provenance"][0]["weights_version"] = "stale"
    with pytest.raises(ValueError, match="stale"):
        record_training_boundary(batch, expected, tmp_path / "absent.npz", max_logprob_error=1.0)

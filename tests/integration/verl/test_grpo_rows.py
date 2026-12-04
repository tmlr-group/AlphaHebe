"""Constructed unequal-turn episodes; real native-estimator parity is tested on GPU host."""

import copy

import pytest

from alphahebe.optimization.methods.model.grpo.advantages import episode_advantages

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")


class Batch:
    def __init__(self, tensors, metadata):
        self.batch, self.non_tensor_batch = tensors, metadata

    def __getitem__(self, indices):
        return Batch(
            {k: v[indices].clone() for k, v in self.batch.items()},
            {k: v[indices].copy() for k, v in self.non_tensor_batch.items()},
        )


def fixture():
    # One 2-turn and one 3-turn episode in a group. Terminal rewards are 1 and 0.
    batch = Batch(
        {
            "response_mask": torch.tensor([[1, 1, 0]] * 5),
            "token_level_rewards": torch.tensor(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ]
            ),
        },
        {
            "traj_uid": np.array(["a", "a", "b", "b", "b"]),
            "uid": np.array(["g"] * 5),
            "turn_index": np.array([0, 1, 0, 1, 2]),
        },
    )
    expected = {
        "episodes": [
            {"trajectory_id": "a", "group_id": "g", "turns": 2, "reward": 1.0},
            {"trajectory_id": "b", "group_id": "g", "turns": 3, "reward": 0.0},
        ]
    }
    return batch, expected


def test_reduce_once_per_episode_then_broadcast_and_preserve_masks():
    batch, expected = fixture()
    original = copy.deepcopy(batch.batch)
    calls = []

    def native(episodes):
        calls.append(episodes)
        assert episodes.batch["token_level_rewards"].tolist() == [[1.0], [0.0]]
        assert episodes.non_tensor_batch["uid"].tolist() == ["g", "g"]
        episodes.batch["advantages"] = torch.tensor([[0.7], [-0.7]])
        episodes.batch["returns"] = episodes.batch["advantages"]
        return episodes

    result = episode_advantages(batch, expected, native)
    assert len(calls) == 1
    assert torch.equal(
        result.batch["advantages"], torch.tensor([[0.7, 0.7, 0]] * 2 + [[-0.7, -0.7, 0]] * 3)
    )
    for key in original:
        assert torch.equal(original[key], result.batch[key])


@pytest.mark.parametrize("change", ["missing", "duplicate", "group", "reward", "mask", "foreign"])
def test_invalid_episode_projection_never_calls_estimator(change):
    batch, expected = fixture()
    if change == "missing":
        batch = batch[np.array([0, 1, 2, 3])]
    elif change == "duplicate":
        batch.non_tensor_batch["turn_index"][1] = 0
    elif change == "group":
        batch.non_tensor_batch["uid"][0] = "x"
    elif change == "reward":
        batch.batch["token_level_rewards"][0, 0] = 1
    elif change == "mask":
        batch.batch["response_mask"][0] = 0
    else:
        batch.non_tensor_batch["traj_uid"][0] = "x"
    with pytest.raises(ValueError):
        episode_advantages(batch, expected, lambda _: pytest.fail("invalid native call"))


def test_reordering_does_not_change_episode_credit():
    batch, expected = fixture()
    batch = batch[np.array([4, 1, 2, 0, 3])]

    def native(episodes):
        episodes.batch["advantages"] = torch.tensor([[1.0], [-1.0]])
        episodes.batch["returns"] = episodes.batch["advantages"]
        return episodes

    result = episode_advantages(batch, expected, native)
    assert result.batch["advantages"][:, 0].tolist() == [-1, 1, -1, 1, -1]


def test_real_dataproto_and_native_grpo_with_unequal_turn_counts():
    pytest.importorskip("verl")
    from tensordict import TensorDict
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import compute_advantage

    fixture_batch, expected = fixture()
    batch = DataProto(
        batch=TensorDict(fixture_batch.batch, batch_size=[5]),
        non_tensor_batch=fixture_batch.non_tensor_batch,
    )
    result = episode_advantages(
        batch, expected, lambda data: compute_advantage(data, adv_estimator="grpo")
    )
    value = 0.5 / (torch.tensor([1.0, 0.0]).std() + 1e-6)
    assert torch.equal(
        result.batch["advantages"][:, 0], torch.tensor([value, value, -value, -value, -value])
    )
    assert not result.batch["advantages"][:, 2].any()

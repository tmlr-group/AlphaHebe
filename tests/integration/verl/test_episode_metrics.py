from importlib import import_module
from types import SimpleNamespace

import pytest

from alphahebe.integrations.apollo import on_policy

np = pytest.importorskip("numpy")
compute_episode_metrics = import_module("alphahebe.backends.verl.metrics").compute_episode_metrics


@pytest.mark.parametrize("as_batch", [False, True])
def test_tool_call_counts_weight_each_trajectory_equally(as_batch: bool) -> None:
    metadata = {
        "traj_uid": np.array(["long", "short", "long", "long"]),
        "tool_callings": np.array([2, 0, 2, 2]),
        "tool_call_count": np.full(4, 9),
        "success_rate": np.full(4, 0.5),
        "success": np.full(4, True),
    }
    batch = SimpleNamespace(non_tensor_batch=metadata) if as_batch else metadata

    assert compute_episode_metrics(batch) == {
        "episode/num_trajectories": 2,
        "episode/tool_call_count": 1.0,
        "episode/success_rate": 0.5,
    }


def test_legacy_episode_metrics_remain_available() -> None:
    assert on_policy.metrics.compute_episode_metrics is compute_episode_metrics
    assert on_policy.compute_episode_metrics is compute_episode_metrics
    assert compute_episode_metrics({"tool_call_count": [1, 3]}) == {"episode/tool_call_count": 2.0}

    metadata = {"traj_uid": ["long", "short", "long"], "success": [True, False, True]}
    assert compute_episode_metrics(metadata) == {
        "episode/num_trajectories": 2,
        "episode/success_rate": 2 / 3,
    }

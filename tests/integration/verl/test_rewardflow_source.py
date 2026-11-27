"""Algorithm regressions adapted from Apollo PR #126 at bd6916ce."""

# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
# Licensed under the Apache License, Version 2.0.

from __future__ import annotations

import math

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("networkx")
pytest.importorskip("verl")

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage  # noqa: E402

from alphahebe.optimization.methods.model.rewardflow.advantage import (  # noqa: E402
    compute_rewardflow_outcome_advantage,
    episode_norm_reward,
)
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig  # noqa: E402
from alphahebe.optimization.methods.model.rewardflow.propagation import (  # noqa: E402
    get_personalization,
    propagate_reward_bfs_ppr,
    propagate_reward_decay,
    propagate_reward_pagerank,
)
from alphahebe.optimization.methods.model.rewardflow.state_normalization import (  # noqa: E402
    STATE_CONTEXT_KEY,
    clean_transition_sequence,
    normalize_trajectory,
)
from alphahebe.optimization.methods.model.rewardflow.trajectory import (  # noqa: E402
    apply_rewardflow_propagation,
)

LINEAR = [(0, "a", 1, 0.0, 0.0), (1, "b", 2, 0.0, 1.0)]

MULTI_SOURCE = [
    (0, "a", 1, 0.0, 0.0),
    (1, "b", 2, 0.0, 1.0),
    (0, "c", 3, 0.0, 0.0),
    (3, "d", 4, 0.0, 1.0),
]

UNREACHABLE = [(0, "a", 1, 0.0, 1.0), (2, "b", 3, 0.0, 0.0)]

REGRESSION = [
    (0, "a", 1, 0.0, 0.0),
    (1, "b", 2, 0.0, 0.0),
    (2, "c", 3, 0.0, 1.0),
    (1, "d", 4, 0.0, 0.0),
]


def _ppr(trajectory, alpha=0.9):
    return propagate_reward_pagerank(
        trajectory,
        alpha=alpha,
        personalization=get_personalization(trajectory),
    )[1]


def _bfs_ppr(trajectory, **kwargs):
    return propagate_reward_bfs_ppr(
        trajectory,
        personalization=get_personalization(trajectory),
        **kwargs,
    )[1]


def test_bfs_ppr_linear_chain_matches_reference_formula():
    gamma = 0.95
    values = _bfs_ppr(LINEAR, gamma=gamma, lam=1.0)
    pagerank = _ppr(LINEAR)
    for node, distance in {0: 2, 1: 1, 2: 0}.items():
        assert values[node] == pytest.approx(gamma**distance + pagerank[node])


def test_bfs_ppr_uses_nearest_success_source():
    gamma = 0.95
    values = _bfs_ppr(MULTI_SOURCE, gamma=gamma, lam=1.0)
    pagerank = _ppr(MULTI_SOURCE)
    distances = {0: 2, 1: 1, 2: 0, 3: 1, 4: 0}
    for node, distance in distances.items():
        assert values[node] == pytest.approx(gamma**distance + pagerank[node])


def test_bfs_ppr_unreachable_and_no_success_behavior():
    values = _bfs_ppr(UNREACHABLE, gamma=0.95, lam=1.0)
    pagerank = _ppr(UNREACHABLE)
    assert values[2] == pytest.approx(pagerank[2])
    assert values[3] == pytest.approx(pagerank[3])

    no_success = [(0, "a", 1, 0.0, 0.0), (1, "b", 2, 0.0, 0.0)]
    assert get_personalization(no_success) is None
    values = _bfs_ppr(no_success, gamma=0.95, lam=1.0)
    assert values == pytest.approx(_ppr(no_success))


def test_explicit_success_nodes_override_positive_transition_rewards():
    transitions = [(0, "partial", 1, 0.0, 0.7), (0, "won", 2, 0.0, 0.0)]

    personalization = get_personalization(transitions, success_nodes={2})
    assert personalization == {0: 0.0, 1: 0.0, 2: 1.0}

    _, values = propagate_reward_decay(
        transitions,
        gamma=0.5,
        success_nodes={2},
    )
    assert values == pytest.approx({0: 0.5, 1: 0.0, 2: 1.0})


def test_decay_potential_is_monotonic_and_differences_telescope():
    gamma = 0.9
    chain = [
        (0, "a", 1, 0.0, 0.0),
        (1, "b", 2, 0.0, 0.0),
        (2, "c", 3, 0.0, 0.0),
    ]
    _, values = propagate_reward_decay(
        chain,
        gamma=gamma,
        success_nodes={3},
    )

    assert values == pytest.approx({0: gamma**3, 1: gamma**2, 2: gamma, 3: 1.0})
    dense_differences = [values[dst] - values[src] for src, _, dst, _, _ in chain]
    assert all(delta > 0.0 for delta in dense_differences)
    assert sum(dense_differences) == pytest.approx(values[3] - values[0])
    assert sum(dense_differences) != pytest.approx(1.0)


def test_propagation_empty_and_lambda_zero():
    graph, values = propagate_reward_bfs_ppr([])
    assert graph.number_of_nodes() == 0
    assert values == {}

    values = _bfs_ppr(LINEAR, gamma=0.95, lam=0.0)
    assert values == pytest.approx({0: 0.95**2, 1: 0.95, 2: 1.0})


def test_decay_and_pagerank_regression_values():
    decay = propagate_reward_decay(REGRESSION, gamma=0.95)[1]
    assert decay == pytest.approx({0: 0.8573749999999999, 1: 0.9025, 2: 0.95, 3: 1.0, 4: 0.0})
    pagerank = propagate_reward_pagerank(
        REGRESSION,
        alpha=0.9,
        personalization=get_personalization(REGRESSION),
    )[1]
    assert pagerank == pytest.approx({0: 0.0, 1: 0.0, 2: 0.0, 3: 10.0, 4: 0.0})


def test_pagerank_function_default_matches_rewardflow_config():
    default_values = propagate_reward_pagerank(REGRESSION)[1]
    configured_values = propagate_reward_pagerank(
        REGRESSION,
        alpha=RewardFlowConfig().pagerank_alpha,
    )[1]

    assert default_values == pytest.approx(configured_values)


def _step(uid, state, reward, *, active=True):
    return {
        "uid": uid,
        "anchor_obs": state,
        "rewards": float(reward),
        "active_masks": active,
    }


def _synthetic_rollouts():
    return [
        [_step("g0", "S0", 0), _step("g0", "S1", 0), _step("g0", "S2", 1)],
        [_step("g0", "S0", 0), _step("g0", "S3", 0), _step("g0", "S2", 1)],
        [_step("g0", "S0", 0), _step("g0", "S1", 0), _step("g0", "S4", 0)],
        [_step("g0", "S0", 0), _step("g0", "S5", 0)],
    ]


def _environment_step(
    state,
    action,
    *,
    data_source,
    info=None,
    reward=0.0,
    active=True,
):
    return {
        "uid": "environment-group",
        "traj_uid": "environment-trajectory",
        "data_source": data_source,
        "anchor_obs": state,
        "responses": f"<think>act</think><action>{action}</action>",
        "rewards": float(reward),
        "active_masks": active,
        "infos": info or {},
    }


def test_alfworld_state_normalization_tracks_inventory_and_object_state():
    trajectory = [
        _environment_step(
            "You are by table 1.",
            "take apple 1 from table 1",
            data_source="alfworld",
            info={"is_action_valid": True},
        ),
        _environment_step(
            "You pick up the apple 1 from the table 1.",
            "heat apple 1 with microwave 1",
            data_source="alfworld",
            info={"is_action_valid": True},
        ),
        _environment_step(
            "You heat the apple 1 using the microwave 1.",
            "look",
            data_source="alfworld",
            info={"is_action_valid": True},
        ),
    ]

    states, actions, environment = normalize_trajectory(trajectory)

    assert environment == "alfworld"
    assert actions == ["take apple 1 from table 1", "heat apple 1 with microwave 1"]
    assert states[0]["state"].endswith("You are carrying nothing.")
    assert states[1]["state"].endswith("You are carrying: apple 1.")
    assert states[2]["state"].endswith("You are carrying: apple 1 (heated).")
    assert trajectory[2]["anchor_obs"] == states[2]["state"]


def test_alfworld_inventory_context_drift_is_reported_without_changing_behavior():
    trajectory = [
        {
            **_environment_step(
                "You are by table 1.",
                "take apple 1 from table 1",
                data_source="alfworld",
                info={"is_action_valid": True},
            ),
            STATE_CONTEXT_KEY: {
                "environment": "alfworld",
                "inventory_state": "You are carrying nothing.",
            },
        },
        {
            **_environment_step(
                "Nothing happens.",
                "look",
                data_source="alfworld",
                info={"is_action_valid": True},
            ),
            STATE_CONTEXT_KEY: {
                "environment": "alfworld",
                "inventory_state": "You are carrying: apple 1.",
            },
        },
    ]

    metrics = apply_rewardflow_propagation(
        [trajectory],
        RewardFlowConfig(propagation="decay"),
    )

    assert metrics["rewardflow/alfworld_inventory_context_rows"] == 2.0
    assert metrics["rewardflow/alfworld_inventory_context_mismatches"] == 1.0
    assert metrics["rewardflow/alfworld_inventory_context_mismatch_rate"] == 0.5
    assert metrics["rewardflow/alfworld_rejected_action_context_rows"] == 1.0
    assert metrics["rewardflow/alfworld_rejected_action_inventory_mismatches"] == 1.0
    assert metrics["rewardflow/alfworld_rejected_action_inventory_mismatch_rate"] == 1.0
    assert trajectory[1]["anchor_obs"].endswith("You are carrying: apple 1.")


def test_alfworld_cleanup_collapses_look_transition_into_next_action():
    trajectory = [
        _environment_step(
            "Kitchen.",
            "look",
            data_source="alfworld",
            info={"is_action_valid": True},
        ),
        _environment_step(
            "Kitchen, viewed again.",
            "take apple 1 from table 1",
            data_source="alfworld",
            info={"is_action_valid": True},
            reward=1.0,
        ),
        _environment_step(
            "You pick up the apple 1 from the table 1.",
            "inventory",
            data_source="alfworld",
            info={"is_action_valid": True},
        ),
    ]

    metrics = apply_rewardflow_propagation([trajectory], RewardFlowConfig(propagation="decay"))

    assert metrics["rewardflow/graph_transitions"] == 1.0


def test_webshop_state_normalization_tracks_ordered_clicked_attributes():
    detail_actions = {
        "has_search_bar": False,
        "clickables": ["Red", "Large", "description", "buy now"],
    }
    trajectory = [
        _environment_step(
            "Search page.",
            "search[red shirt]",
            data_source="webshop",
            info={
                "available_actions": {
                    "has_search_bar": False,
                    "clickables": ["SKU-1"],
                }
            },
        ),
        _environment_step(
            "Results page.",
            "click[SKU-1]",
            data_source="webshop",
            info={"available_actions": detail_actions},
        ),
        _environment_step(
            "Product page.",
            "click[Red]",
            data_source="webshop",
            info={"available_actions": detail_actions},
        ),
        _environment_step(
            "Product page.",
            "click[Large]",
            data_source="webshop",
            info={"available_actions": detail_actions},
        ),
        _environment_step(
            "Product page.",
            "click[buy now]",
            data_source="webshop",
            info={"available_actions": detail_actions},
        ),
    ]

    states, actions, environment = normalize_trajectory(trajectory)

    assert environment == "webshop"
    assert actions == [
        "search[red shirt]",
        "click[SKU-1]",
        "click[Red]",
        "click[Large]",
    ]
    assert "clicked attributes" not in states[2]["state"]
    assert states[3]["state"].endswith("clicked attributes: [Red]")
    assert states[4]["state"].endswith("clicked attributes: [Red, Large]")
    assert trajectory[4]["anchor_obs"] == states[4]["state"]


@pytest.mark.parametrize("mode", ["decay", "pagerank", "bfs_ppr"])
def test_trajectory_propagation_populates_finite_step_rewards(mode):
    rollouts = _synthetic_rollouts()
    settings = RewardFlowConfig(propagation=mode, pagerank_alpha=0.35)
    metrics = apply_rewardflow_propagation(rollouts, settings)

    assert metrics["rewardflow/graph_groups"] == 1.0
    assert metrics["rewardflow/graph_states"] == 6.0
    assert metrics["rewardflow/graph_transitions"] == 7.0
    for trajectory in rollouts:
        for step in trajectory:
            assert math.isfinite(step["step_rewards"])
            assert math.isfinite(step["step_rewards_abs"])
    assert rollouts[0][-1]["step_rewards"] == 1.0


@pytest.mark.parametrize("mode", ["decay", "pagerank", "bfs_ppr"])
def test_live_propagation_uses_won_instead_of_raw_reward(mode):
    failed_partial = [
        {
            **_step("failed", "F0", 0.7),
            "responses": "<action>partial</action>",
        },
        {
            **_step("failed", "F1", 0.7),
            "responses": "<action>finish</action>",
        },
    ]
    successful_zero_reward = [
        {
            **_step("success", "S0", 0.0),
            "responses": "<action>advance</action>",
        },
        {
            **_step("success", "S1", 0.0),
            "responses": "<action>finish</action>",
        },
    ]

    apply_rewardflow_propagation(
        [failed_partial, successful_zero_reward],
        RewardFlowConfig(propagation=mode, difference=False),
        task_success=[False, True],
    )

    assert [row["step_rewards"] for row in failed_partial] == [0.0, 0.0]
    assert successful_zero_reward[-1]["step_rewards"] > 0.0


def test_live_graph_propagates_across_trajectories_in_one_prompt_group():
    successful = [
        {
            **_step("shared-prompt", "Start", 0.0),
            "traj_uid": "successful",
            "responses": "<action>reach bridge</action>",
        },
        {
            **_step("shared-prompt", "Bridge", 0.0),
            "traj_uid": "successful",
            "responses": "<action>finish</action>",
        },
    ]
    failed = [
        {
            **_step("shared-prompt", "Failed branch", 0.0),
            "traj_uid": "failed",
            "responses": "<action>reach bridge</action>",
        },
        {
            **_step("shared-prompt", "Bridge", 0.0),
            "traj_uid": "failed",
            "responses": "<action>wrong turn</action>",
        },
    ]

    metrics = apply_rewardflow_propagation(
        [successful, failed],
        RewardFlowConfig(propagation="decay", gamma=0.9, difference=True),
        task_success=[True, False],
    )

    assert metrics["rewardflow/graph_groups"] == 1.0
    assert failed[0]["step_rewards"] > 0.0
    assert failed[1]["step_rewards"] < 0.0

    isolated_failure = [dict(row) for row in failed]
    for row in isolated_failure:
        row["uid"] = "no-success-prompt"
    apply_rewardflow_propagation(
        [isolated_failure],
        RewardFlowConfig(propagation="decay", gamma=0.9, difference=True),
        task_success=[False],
    )
    assert [row["step_rewards"] for row in isolated_failure] == [0.0, 0.0]


def _validity_rollout(*, uid, first_row_fields):
    return [
        {
            **_step(uid, "S0", 0.0),
            "responses": "<action>first</action>",
            **first_row_fields,
        },
        {
            **_step(uid, "S1", 0.0),
            "responses": "<action>second</action>",
            "is_env_action_valid": True,
        },
        {
            **_step(uid, "S2", 0.0),
            "responses": "<action>finish</action>",
        },
    ]


def test_graph_prunes_only_explicit_environment_invalid_actions():
    # RewardFlow-Dev stored the combined flag for the token penalty but did not
    # consume it during graph construction. Preserve that behavior when the new
    # split signal is absent.
    legacy_combined_invalid = _validity_rollout(
        uid="legacy",
        first_row_fields={"is_action_valid": False},
    )
    legacy_metrics = apply_rewardflow_propagation(
        [legacy_combined_invalid],
        RewardFlowConfig(propagation="decay"),
        task_success=[False],
    )
    assert legacy_metrics["rewardflow/graph_transitions"] == 3.0
    assert legacy_metrics["rewardflow/invalid_env_edges_pruned"] == 0.0

    # A missing <think> block may make the response format invalid while the
    # canonical environment action is legal and produces a real transition.
    format_invalid_env_valid = _validity_rollout(
        uid="format-invalid",
        first_row_fields={
            "is_action_valid": False,
            "is_response_format_valid": False,
            "is_env_action_valid": True,
        },
    )
    format_metrics = apply_rewardflow_propagation(
        [format_invalid_env_valid],
        RewardFlowConfig(propagation="decay"),
        task_success=[False],
    )
    assert format_metrics["rewardflow/graph_transitions"] == 3.0
    assert format_metrics["rewardflow/invalid_env_edges_pruned"] == 0.0

    env_invalid = _validity_rollout(
        uid="env-invalid",
        first_row_fields={
            "is_action_valid": False,
            "is_response_format_valid": True,
            "is_env_action_valid": False,
        },
    )
    invalid_metrics = apply_rewardflow_propagation(
        [env_invalid],
        RewardFlowConfig(propagation="decay"),
        task_success=[False],
    )
    assert invalid_metrics["rewardflow/graph_transitions"] == 2.0
    assert invalid_metrics["rewardflow/invalid_env_edges_pruned"] == 1.0


def test_graph_reads_offline_environment_validity_from_infos():
    offline = _validity_rollout(
        uid="offline",
        first_row_fields={"infos": {"is_env_action_valid": False}},
    )
    metrics = apply_rewardflow_propagation(
        [offline],
        RewardFlowConfig(propagation="decay"),
        task_success=[False],
    )
    assert metrics["rewardflow/graph_transitions"] == 2.0
    assert metrics["rewardflow/invalid_env_edges_pruned"] == 1.0


def test_alfworld_inactive_mask_is_not_treated_as_success():
    failed = [
        _environment_step(
            "Kitchen.",
            "look",
            data_source="alfworld",
        ),
        _environment_step(
            "Timed out.",
            "look",
            data_source="alfworld",
            active=False,
        ),
    ]
    states, _, _ = normalize_trajectory(failed, task_success=False)
    assert states[-1]["state"] == "Episode finished without task success."
    assert states[-1]["is_success_terminal"] is False
    assert states[-1]["is_terminal"] is True
    assert states[-1]["is_synthetic_terminal"] is False

    won = [dict(row) for row in failed]
    states, _, _ = normalize_trajectory(won, task_success=True)
    assert states[-1]["state"] == "You Won!"
    assert states[-1]["is_success_terminal"] is True


def test_all_done_success_adds_graph_only_terminal_for_last_action():
    trajectory = [
        {
            **_step("success", "S0", 0.0),
            "responses": "<action>advance</action>",
        },
        {
            **_step("success", "S1", 0.4),
            "responses": "<action>finish</action>",
        },
    ]
    original_length = len(trajectory)

    states, actions, _ = normalize_trajectory(trajectory, task_success=True)

    assert len(trajectory) == original_length
    assert [row["anchor_obs"] for row in trajectory] == ["S0", "S1"]
    assert actions == ["advance", "finish"]
    assert len(states) == len(actions) + 1
    assert states[-1] == {
        "state": "Task completed successfully.",
        "reward": 0.4,
        "is_success_terminal": True,
        "is_terminal": True,
        "is_synthetic_terminal": True,
    }

    metrics = apply_rewardflow_propagation(
        [trajectory],
        RewardFlowConfig(propagation="decay", difference=False),
        task_success=[True],
    )
    assert metrics["rewardflow/graph_transitions"] == 2.0
    assert metrics["rewardflow/synthetic_terminal_states"] == 1.0
    assert trajectory[-1]["step_rewards"] == pytest.approx(1.0)


def test_early_success_uses_inactive_terminal_row_without_synthetic_state():
    trajectory = [
        {
            **_step("success", "S0", 0.0),
            "responses": "<action>advance</action>",
        },
        {
            **_step("success", "S1", 1.0),
            "responses": "<action>finish</action>",
        },
        {
            **_step("success", "Environment terminal observation", 0.0, active=False),
            "responses": "<action>unused padded action</action>",
        },
    ]

    states, actions, _ = normalize_trajectory(trajectory, task_success=True)

    assert actions == ["advance", "finish"]
    assert len(states) == len(trajectory)
    assert states[-1]["state"] == "Task completed successfully."
    assert states[-1]["is_terminal"] is True
    assert states[-1]["is_success_terminal"] is True
    assert states[-1]["is_synthetic_terminal"] is False

    metrics = apply_rewardflow_propagation(
        [trajectory],
        RewardFlowConfig(propagation="decay", difference=False),
        task_success=[True],
    )
    assert metrics["rewardflow/graph_transitions"] == 2.0
    assert metrics["rewardflow/synthetic_terminal_states"] == 0.0
    assert trajectory[1]["step_rewards"] == pytest.approx(1.0)
    assert trajectory[2]["step_rewards"] == 0.0


def test_all_done_failure_or_timeout_retains_last_action_without_success_seed():
    trajectory = [
        {
            **_step("timeout", "S0", 0.0),
            "responses": "<action>advance</action>",
        },
        {
            **_step("timeout", "S1", 0.7),
            "responses": "<action>last attempt</action>",
        },
    ]
    original_length = len(trajectory)

    states, actions, _ = normalize_trajectory(trajectory, task_success=False)

    assert len(trajectory) == original_length
    assert actions == ["advance", "last attempt"]
    assert len(states) == len(actions) + 1
    assert states[-1] == {
        "state": "Episode finished without task success.",
        "reward": 0.7,
        "is_success_terminal": False,
        "is_terminal": True,
        "is_synthetic_terminal": True,
    }

    metrics = apply_rewardflow_propagation(
        [trajectory],
        RewardFlowConfig(propagation="decay", difference=False),
        task_success=[False],
    )
    assert metrics["rewardflow/graph_transitions"] == 2.0
    assert metrics["rewardflow/synthetic_terminal_states"] == 1.0
    assert [row["step_rewards"] for row in trajectory] == [0.0, 0.0]


def test_alfworld_cleanup_collapses_utility_and_noop_steps():
    transitions = [
        (0, "look", 1, 0.0, 0.0),
        (1, "examine apple 1", 2, 0.0, 0.0),
        (2, "take apple 1 from table 1", 3, 0.0, 1.0),
    ]
    cleaned = clean_transition_sequence(
        transitions,
        {0: "S0", 1: "S1", 2: "Nothing happens", 3: "S3"},
        "alfworld",
    )
    assert cleaned == [(0, "take apple 1 from table 1", 3, 0.0, 1.0)]


def test_similarity_mode_handles_alfworld_cleanup_end_to_end():
    trajectory = [
        _environment_step("S0", "look", data_source="alfworld"),
        _environment_step("S1", "examine table 1", data_source="alfworld"),
        _environment_step(
            "Nothing happens",
            "take apple 1 from table 1",
            data_source="alfworld",
        ),
        _environment_step(
            "S3",
            "look",
            data_source="alfworld",
            reward=1.0,
            active=False,
        ),
    ]

    metrics = apply_rewardflow_propagation(
        [trajectory],
        RewardFlowConfig(
            propagation="decay",
            enable_similarity=True,
            similarity_threshold=1.0,
        ),
        task_success=[True],
    )

    assert metrics["rewardflow/graph_transitions"] == 1.0
    assert all(math.isfinite(row["step_rewards"]) for row in trajectory)


def test_webshop_state_normalization_tracks_clicked_attributes_in_order():
    search_actions = {"has_search_bar": True, "clickables": ["Red Shirt"]}
    detail_actions = {
        "has_search_bar": False,
        "clickables": ["Red", "Large", "description", "buy now"],
    }
    trajectory = [
        {
            **_step("g", "Search results", 0),
            "data_source": "webshop",
            "responses": "<think>open</think><action>click[Red Shirt]</action>",
            STATE_CONTEXT_KEY: {
                "environment": "webshop",
                "available_actions": search_actions,
            },
        },
        {
            **_step("g", "Red Shirt detail", 0),
            "data_source": "webshop",
            "responses": "<think>color</think><action>click[Red]</action>",
            STATE_CONTEXT_KEY: {
                "environment": "webshop",
                "available_actions": detail_actions,
            },
        },
        {
            **_step("g", "Red Shirt detail", 1),
            "data_source": "webshop",
            STATE_CONTEXT_KEY: {
                "environment": "webshop",
                "available_actions": detail_actions,
            },
        },
    ]

    states, _, environment = normalize_trajectory(trajectory)

    assert environment == "webshop"
    assert "clicked attributes" not in states[1]["state"]
    assert states[2]["state"].endswith("clicked attributes: [Red]")


def test_rewardflow_advantage_combines_episode_and_state_groups():
    token_rewards = torch.tensor([[1.0], [1.0], [0.0], [0.0]])
    step_rewards = torch.tensor([1.0, 3.0, 2.0, 2.0])
    # verl response masks are integer tensors; propagated float rewards must not
    # be truncated to the mask dtype.
    response_mask = torch.ones(4, 1, dtype=torch.long)
    advantages, returns = compute_rewardflow_outcome_advantage(
        token_level_rewards=token_rewards,
        step_rewards=step_rewards,
        response_mask=response_mask,
        anchor_obs=np.array(["S0", "S0", "S1", "S1"], dtype=object),
        index=np.array(["g", "g", "g", "g"], dtype=object),
        traj_index=np.array(["t0", "t1", "t2", "t3"], dtype=object),
    )
    expected = torch.tensor([[-0.5], [1.5], [-0.5], [-0.5]])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected)
    assert returns is not advantages


@pytest.mark.parametrize(
    ("mode", "grpo_uses_std"),
    [("mean_norm", False), ("mean_std_norm", True)],
)
def test_terminal_only_rewardflow_reduces_to_row_level_grpo(mode, grpo_uses_std):
    token_rewards = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    response_mask = torch.tensor([[1, 1], [1, 1], [1, 1], [1, 0]], dtype=torch.long)
    groups = np.array(["g", "g", "g", "g"], dtype=object)

    rewardflow_advantages, rewardflow_returns = compute_rewardflow_outcome_advantage(
        token_level_rewards=token_rewards,
        step_rewards=torch.zeros(4),
        response_mask=response_mask,
        anchor_obs=np.array(["S0", "S0", "S0", "S0"], dtype=object),
        index=groups,
        traj_index=np.array(["t0", "t1", "t2", "t3"], dtype=object),
        episode_advantage_w=1.0,
        step_advantage_w=0.0,
        mode=mode,
    )
    grpo_advantages, grpo_returns = compute_grpo_outcome_advantage(
        token_level_rewards=token_rewards,
        response_mask=response_mask,
        index=groups,
        norm_adv_by_std_in_grpo=grpo_uses_std,
    )

    torch.testing.assert_close(rewardflow_advantages, grpo_advantages)
    torch.testing.assert_close(rewardflow_returns, grpo_returns)


def test_episode_advantage_preserves_reference_row_weighting_for_unequal_lengths():
    # RewardFlow-Dev@17a1460 defaults compute_mean_std_cross_all_data=True:
    # the successful three-turn trajectory contributes three 1s while the
    # failed one-turn trajectory contributes one 0, so the row mean is 0.75.
    token_rewards = torch.tensor([[1.0], [1.0], [1.0], [0.0]])
    response_mask = torch.ones(4, 1)
    prompt_groups = np.array(["g", "g", "g", "g"], dtype=object)
    trajectory_ids = np.array(["long", "long", "long", "short"], dtype=object)

    row_weighted = episode_norm_reward(
        token_level_rewards=token_rewards,
        response_mask=response_mask,
        index=prompt_groups,
        traj_index=trajectory_ids,
        remove_std=True,
    )
    trajectory_equal = episode_norm_reward(
        token_level_rewards=token_rewards,
        response_mask=response_mask,
        index=prompt_groups,
        traj_index=trajectory_ids,
        remove_std=True,
        compute_mean_std_cross_all_data=False,
    )

    torch.testing.assert_close(
        row_weighted,
        torch.tensor([[0.25], [0.25], [0.25], [-0.75]]),
    )
    torch.testing.assert_close(
        trajectory_equal,
        torch.tensor([[0.5], [0.5], [0.5], [-0.5]]),
    )

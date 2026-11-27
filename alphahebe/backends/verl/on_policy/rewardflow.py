"""Bind RewardFlow graphs and advantages to the native actor's token rows."""

from __future__ import annotations

import numpy as np
import torch

from alphahebe.optimization.methods.model.rewardflow.advantage import (
    compute_rewardflow_outcome_advantage,
)
from alphahebe.optimization.methods.model.rewardflow.state_normalization import STATE_CONTEXT_KEY
from alphahebe.optimization.methods.model.rewardflow.trajectory import apply_rewardflow_propagation


def prepare_rewardflow(samples, captures, groups, settings):
    """Build the state graph while every native episode still has all its turns."""
    trajectories = []
    for sample, capture in zip(samples, captures, strict=True):
        environment = capture["environment"]
        rows = [
            {
                "uid": groups[sample.task_id],
                "anchor_obs": state["observation"],
                "responses": state["action"],
                "rewards": state.get("reward", 0.0),
                "active_masks": True,
                "data_source": environment,
                STATE_CONTEXT_KEY: {**state.get("state_context", {}), "environment": environment},
                **(
                    {"is_env_action_valid": state["is_env_action_valid"]}
                    if state.get("is_env_action_valid") is not None
                    else {}
                ),
            }
            for state in capture["turns"]
        ]
        if capture.get("terminal_observation") is not None:
            rows.append(
                {
                    "uid": groups[sample.task_id],
                    "anchor_obs": capture["terminal_observation"],
                    "active_masks": False,
                    "data_source": environment,
                    STATE_CONTEXT_KEY: {
                        **capture.get("terminal_state_context", {}),
                        "environment": environment,
                    },
                }
            )
        trajectories.append(rows)
    metrics = apply_rewardflow_propagation(
        trajectories, settings, task_success=[sample.success for sample in samples]
    )
    rows = [
        (row["anchor_obs"], row["step_rewards"], row["step_rewards_abs"], sample.reward)
        for sample, trajectory in zip(samples, trajectories, strict=True)
        for row in trajectory
        if row["active_masks"]
    ]
    return rows, metrics


def rewardflow_advantage(batch, settings):
    """Apply the Apollo row-weighted objective, preserving native scalar scores."""
    tensors, metadata = batch.batch, batch.non_tensor_batch
    mask = tensors["response_mask"]
    rewards = tensors["token_level_rewards"]
    row_rewards = tensors["rewardflow_episode_reward"]
    # The original objective broadcasts the episode scalar to each retained
    # turn for normalization. The actor's task-score and penalty tensors stay
    # independent of this projection.
    outcome_rewards = torch.zeros_like(rewards)
    outcome_rewards[:, 0] = row_rewards * mask.any(dim=-1)
    advantages, returns, episode, dense = compute_rewardflow_outcome_advantage(
        outcome_rewards,
        tensors["step_rewards"],
        mask,
        metadata["rewardflow_anchor_obs"],
        metadata["uid"],
        metadata["traj_uid"],
        episode_advantage_w=settings.episode_advantage_weight,
        step_advantage_w=settings.step_advantage_weight,
        mode=settings.advantage_mode,
        return_components=True,
    )
    tensors["advantages"], tensors["returns"] = advantages, returns
    tensors["rewardflow_episode_advantage"] = episode
    tensors["rewardflow_step_advantage"] = dense
    valid = mask.sum().clamp_min(1)
    return {
        "rewardflow/episode_advantage_mean": (episode.sum() / valid).item(),
        "rewardflow/step_advantage_mean": (dense.sum() / valid).item(),
    }


def attach_rewardflow_rows(batch, rows):
    anchors, dense, absolute, episode = zip(*rows, strict=True)
    batch.non_tensor_batch["rewardflow_anchor_obs"] = np.asarray(anchors, dtype=object)
    for key, values in (
        ("step_rewards", dense),
        ("step_rewards_abs", absolute),
        ("rewardflow_episode_reward", episode),
    ):
        batch.batch[key] = torch.as_tensor(values, dtype=batch.batch["rm_scores"].dtype)

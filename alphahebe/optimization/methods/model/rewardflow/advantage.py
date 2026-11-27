# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Episode- and state-group advantage computation for RewardFlow."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch


def to_hashable(value: Any) -> Any:
    if isinstance(value, (int, float, str, bool, type(None))):
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, np.ndarray):
        return tuple(to_hashable(item) for item in value.reshape(-1))
    if isinstance(value, (list, tuple)):
        return tuple(to_hashable(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((key, to_hashable(item)) for key, item in value.items()))
    raise TypeError(f"Unsupported state type: {type(value)!r}")


def build_step_group(anchor_obs: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Build deterministic state-group keys scoped by episode group."""

    if len(anchor_obs) != len(index):
        raise ValueError("anchor_obs and index must have the same length")
    groups = np.empty(len(anchor_obs), dtype=object)
    for row, (episode_uid, observation) in enumerate(zip(index, anchor_obs, strict=True)):
        groups[row] = (to_hashable(episode_uid), to_hashable(observation))
    return groups


def _normalize_group_scores(
    scores: torch.Tensor,
    groups: np.ndarray,
    *,
    epsilon: float,
    remove_std: bool,
    singleton_mean_zero: bool,
) -> torch.Tensor:
    grouped_rows: dict[Any, list[int]] = defaultdict(list)
    for row, group in enumerate(groups):
        grouped_rows[to_hashable(group)].append(row)

    normalized = scores.clone()
    with torch.no_grad():
        for rows in grouped_rows.values():
            values = torch.stack([scores[row] for row in rows])
            if len(rows) == 1 and singleton_mean_zero:
                mean = scores.new_tensor(0.0)
                std = scores.new_tensor(1.0)
            else:
                mean = values.mean()
                std = values.std() if len(rows) > 1 else scores.new_tensor(1.0)
            for row in rows:
                if remove_std:
                    normalized[row] = scores[row] - mean
                else:
                    normalized[row] = (scores[row] - mean) / (std + epsilon)
    return normalized


def episode_norm_reward(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    traj_index: np.ndarray | None = None,
    epsilon: float = 1e-6,
    remove_std: bool = True,
    compute_mean_std_cross_all_data: bool = True,
) -> torch.Tensor:
    """Normalize episode outcomes within each prompt group.

    The default reproduces RewardFlow's row-weighted grouping. Setting
    ``compute_mean_std_cross_all_data=False`` keeps one row per trajectory.
    """

    scores = token_level_rewards.sum(dim=-1)
    if len(scores) != len(index):
        raise ValueError("token_level_rewards and index must have the same batch size")

    groups = np.asarray(index, dtype=object)
    if not compute_mean_std_cross_all_data:
        if traj_index is None:
            raise ValueError("traj_index is required for per-trajectory normalization")
        if len(traj_index) != len(index):
            raise ValueError("traj_index and index must have the same length")
        first_rows: dict[tuple[Any, Any], int] = {}
        for row, pair in enumerate(zip(index, traj_index, strict=True)):
            first_rows.setdefault((to_hashable(pair[0]), to_hashable(pair[1])), row)
        group_scores: dict[Any, list[torch.Tensor]] = defaultdict(list)
        for (episode_uid, _traj_uid), row in first_rows.items():
            group_scores[episode_uid].append(scores[row])
        normalized = scores.clone()
        with torch.no_grad():
            for row, episode_uid in enumerate(index):
                values = torch.stack(group_scores[to_hashable(episode_uid)])
                if len(values) == 1:
                    mean = scores.new_tensor(0.0)
                    std = scores.new_tensor(1.0)
                else:
                    mean = values.mean()
                    std = values.std()
                normalized[row] = (
                    scores[row] - mean if remove_std else (scores[row] - mean) / (std + epsilon)
                )
    else:
        normalized = _normalize_group_scores(
            scores,
            groups,
            epsilon=epsilon,
            remove_std=remove_std,
            singleton_mean_zero=True,
        )
    return normalized.unsqueeze(-1).expand_as(response_mask) * response_mask


def step_norm_reward(
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    index: np.ndarray,
    epsilon: float = 1e-6,
    remove_std: bool = True,
) -> torch.Tensor:
    """Normalize propagated rewards within identical state groups."""

    scores = step_rewards.to(device=response_mask.device).reshape(-1)
    if not torch.is_floating_point(scores):
        scores = scores.float()
    if len(scores) != len(index):
        raise ValueError("step_rewards and index must have the same batch size")
    normalized = _normalize_group_scores(
        scores,
        np.asarray(index, dtype=object),
        epsilon=epsilon,
        remove_std=remove_std,
        singleton_mean_zero=False,
    )
    return normalized.unsqueeze(-1).expand_as(response_mask) * response_mask


def compute_rewardflow_outcome_advantage(
    token_level_rewards: torch.Tensor,
    step_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    anchor_obs: np.ndarray,
    index: np.ndarray,
    traj_index: np.ndarray,
    epsilon: float = 1e-6,
    episode_advantage_w: float = 1.0,
    step_advantage_w: float = 1.0,
    mode: str = "mean_norm",
    *,
    return_components: bool = False,
):
    """Combine episode outcome and propagated state-group advantages."""

    if mode == "mean_std_norm":
        remove_std = False
    elif mode == "mean_norm":
        remove_std = True
    else:
        raise ValueError(f"Unknown RewardFlow advantage mode: {mode!r}")

    episode_advantages = episode_norm_reward(
        token_level_rewards=token_level_rewards,
        response_mask=response_mask,
        index=index,
        traj_index=traj_index,
        epsilon=epsilon,
        remove_std=remove_std,
        # RewardFlow-Dev@17a1460 calls this the more stable default. It
        # intentionally weights a trajectory once per retained turn row; keep
        # that reference behavior explicit instead of silently presenting it
        # as Eq. 8's equal-per-trajectory normalization.
        compute_mean_std_cross_all_data=True,
    )
    step_groups = build_step_group(anchor_obs, index)
    step_advantages = step_norm_reward(
        step_rewards,
        response_mask,
        step_groups,
        epsilon,
        remove_std,
    )
    advantages = episode_advantage_w * episode_advantages + step_advantage_w * step_advantages
    returns = advantages.clone()
    if return_components:
        return advantages, returns, episode_advantages, step_advantages
    return advantages, returns

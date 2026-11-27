# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (RewardFlow) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Package-local configuration for RewardFlow."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RewardFlowConfig:
    """Reward propagation and advantage normalization settings."""

    gamma: float = 0.95
    episode_advantage_weight: float = 1.0
    step_advantage_weight: float = 1.0
    advantage_mode: str = "mean_norm"
    difference: bool = True
    propagation: str = "decay"
    pagerank_alpha: float = 0.35
    bfs_ppr_lambda: float = 1.0
    max_iterations: int = 1000
    enable_similarity: bool = False
    similarity_threshold: float = 0.95

    def __post_init__(self) -> None:
        if type(self.difference) is not bool or type(self.enable_similarity) is not bool:
            raise ValueError("RewardFlow feature flags must be boolean")
        for name in (
            "gamma",
            "episode_advantage_weight",
            "step_advantage_weight",
            "pagerank_alpha",
            "bfs_ppr_lambda",
            "similarity_threshold",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"RewardFlow {name} must be finite")
        if self.propagation not in {"decay", "pagerank", "bfs_ppr"}:
            raise ValueError(
                "rewardflow.propagation must be one of "
                "'decay', 'pagerank', or 'bfs_ppr'; "
                f"got {self.propagation!r}"
            )
        if self.advantage_mode not in {"mean_norm", "mean_std_norm"}:
            raise ValueError(
                "rewardflow.advantage_mode must be 'mean_norm' or "
                f"'mean_std_norm'; got {self.advantage_mode!r}"
            )
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"RewardFlow gamma must be in [0, 1], got {self.gamma}")
        if not 0.0 < self.pagerank_alpha < 1.0:
            raise ValueError(
                f"rewardflow.pagerank_alpha must be in (0, 1), got {self.pagerank_alpha}"
            )
        if self.bfs_ppr_lambda < 0.0:
            raise ValueError(
                f"rewardflow.bfs_ppr_lambda must be non-negative, got {self.bfs_ppr_lambda}"
            )
        if type(self.max_iterations) is not int or self.max_iterations <= 0:
            raise ValueError(
                f"rewardflow.max_iterations must be positive, got {self.max_iterations}"
            )
        if not 0.0 <= self.similarity_threshold <= 1.0:
            raise ValueError("RewardFlow similarity_threshold must be in [0, 1]")

# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Episode metrics shared by trainers that consume verl batches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from verl import DataProto


def compute_episode_metrics(batch: DataProto | Mapping[str, Any]) -> dict[str, int | float]:
    """Compute metrics from a verl batch or its non-tensor metadata.

    The rollout repeats each trajectory's total tool calls on its step rows.
    Average one total per trajectory when IDs are present. Without IDs, each
    row contributes as before. Fields absent from the metadata are omitted.
    """
    metrics: dict[str, int | float] = {}
    metadata = batch if isinstance(batch, Mapping) else batch.non_tensor_batch
    first_rows = None
    if "traj_uid" in metadata:
        rows_by_trajectory = {}
        for index, trajectory_id in enumerate(metadata["traj_uid"]):
            rows_by_trajectory.setdefault(trajectory_id, index)
        first_rows = list(rows_by_trajectory.values())
        metrics["episode/num_trajectories"] = len(first_rows)
    for key in ("tool_callings", "tool_call_count"):
        if key in metadata:
            counts = np.asarray(metadata[key], dtype=float)
            if first_rows is not None:
                counts = counts[first_rows]
            metrics["episode/tool_call_count"] = float(np.mean(counts))
            break
    # Modern success rates are broadcast across rows. Legacy flags remain row-level.
    for key in ("success_rate", "success"):
        if key in metadata:
            metrics["episode/success_rate"] = float(np.mean(np.asarray(metadata[key], dtype=float)))
            break
    return metrics

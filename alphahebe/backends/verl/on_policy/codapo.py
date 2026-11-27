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

"""CoDaPO dispatch and paired updates on Hebe's pinned verl trainer."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import torch
from verl.trainer.ppo.core_algos import get_adv_estimator_fn, register_adv_est

from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.codapo.weighting import codapo_advantages

logger = logging.getLogger(__name__)


@register_adv_est("codapo")
def compute_codapo_advantage(
    token_level_rewards,
    response_mask,
    index,
    *,
    batch,
    outcome_scores,
    norm_adv_by_std_in_grpo=True,
    weight_offset=0.1,
):
    """Keep verl's two-return contract and expose weights to CoDaSampling."""
    advantages, returns, weights = codapo_advantages(
        token_level_rewards,
        response_mask,
        batch["old_log_probs"],
        index,
        outcome_scores,
        norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        weight_offset=weight_offset,
    )
    batch["codapo_weights"] = weights
    return advantages, returns


def select_codapo_top_questions(weights, groups, percentile):
    """Select by quantile in first-seen order, including every tie."""
    grouped = defaultdict(list)
    for weight, group in zip(weights, groups, strict=True):
        if not group.startswith("__pad_"):
            grouped[group].append(weight.item())
    if not grouped:
        raise ValueError("CoDaPO requires at least one real question group")
    for group, values in grouped.items():
        tensor = torch.tensor(values)
        if not torch.allclose(tensor, tensor[0]):
            raise ValueError(f"CoDaPO weight differs within question group {group!r}")
    means = {group: values[0] for group, values in grouped.items()}
    threshold = torch.quantile(torch.tensor(list(means.values())), percentile).item()
    return [group for group, weight in means.items() if weight >= threshold]


class DuplicateBatchDataLoader:
    """Yield the same input batch twice and retain the native loader's state API."""

    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for batch in self.loader:
            yield batch
            yield batch

    def __len__(self):
        return 2 * len(self.loader)

    def state_dict(self):
        return self.loader.state_dict()

    def load_state_dict(self, state_dict):
        return self.loader.load_state_dict(state_dict)


def reorganize_batch_for_odd_step(batch, question_by_task, selected_questions, repeat_count):
    """Repeat matching groups in input order and truncate to the original batch size."""
    groups = defaultdict(list)
    task_ids = batch.non_tensor_batch.get("task_id")
    if task_ids is None or set(task_ids) != set(question_by_task):
        raise ValueError("CoDaPO duplicated batch is missing the selected question identities")
    for index, task_id in enumerate(task_ids):
        question = question_by_task[task_id]
        if question in selected_questions:
            groups[question].append(index)
    if not groups or set(groups) != selected_questions:
        raise ValueError("CoDaPO could not bind the entire selected question subset")
    cycle = []
    for rows in groups.values():
        remaining = len(batch) - len(cycle)
        repetitions = min(repeat_count, (remaining + len(rows) - 1) // len(rows))
        cycle.extend((rows * repetitions)[:remaining])
        if len(cycle) == len(batch):
            break
    indices = (cycle * ((len(batch) + len(cycle) - 1) // len(cycle)))[: len(batch)]
    focused = batch[np.asarray(indices)]
    # Each repeated dispatch is a fresh, complete rollout group. Stable question
    # identity is carried separately; copying a group uid would merge repeats.
    focused.non_tensor_batch["uid"] = batch.non_tensor_batch["uid"].copy()
    focused.non_tensor_batch["question_key"] = np.array(
        [question_by_task[task] for task in focused.non_tensor_batch["task_id"]], dtype=object
    )
    return focused


class CoDaPOLearning:
    """Bind even-step selection to the next yield of the same input batch."""

    def __init__(self, config: CoDaPOConfig):
        self.config = config
        self.selection = None
        recommended = 1 / (1 - config.percentile)
        if abs(config.repeat_count - recommended) > 0.5:
            logger.warning(
                "CoDaPO repeat_count=%d differs from 1/(1-percentile)=%.2f",
                config.repeat_count,
                recommended,
            )

    def before_rollout(self, batch, batch_idx, metrics):
        if batch_idx % 2 == 0:
            if self.selection is not None:
                raise RuntimeError("CoDaPO previous selection was not applied")
            return batch
        if self.selection is None:
            raise RuntimeError("CoDaPO odd update requires selection from the preceding even step")
        questions, selected = self.selection
        batch = reorganize_batch_for_odd_step(batch, questions, selected, self.config.repeat_count)
        self.selection = None
        metrics["episode/codapo_reorganized_count"] = len(batch)
        return batch

    def compute_advantage(self, data, batch_idx, metrics, *, normalize):
        groups = data.non_tensor_batch["uid"]
        real = np.array([not group.startswith("__pad_") for group in groups])
        raw_success = data.non_tensor_batch.get("is_success_terminal")
        if raw_success is None or any(
            not isinstance(value, (bool, np.bool_)) for value in raw_success[real]
        ):
            raise ValueError("CoDaPO requires explicit boolean terminal success for every real row")
        rewards = data.batch["token_level_rewards"]
        terminal_success = np.zeros(len(data), dtype=bool)
        terminal_success[real] = raw_success[real]
        outcome = torch.as_tensor(terminal_success, device=rewards.device)
        estimator = get_adv_estimator_fn("codapo")
        data.batch["advantages"], data.batch["returns"] = estimator(
            rewards,
            data.batch["response_mask"],
            groups,
            batch=data.batch,
            outcome_scores=outcome,
            norm_adv_by_std_in_grpo=normalize,
            weight_offset=self.config.weight_offset,
        )
        weights = data.batch["codapo_weights"]
        if not real.any() or not torch.isfinite(weights).all():
            raise ValueError("CoDaPO requires finite weights for real question groups")
        metrics["episode/codapo_weight_mean"] = weights[real].mean().item()
        if batch_idx % 2 == 0:
            task_ids = data.non_tensor_batch.get("task_id")
            keys = data.non_tensor_batch.get("question_key")
            if task_ids is None or keys is None:
                raise ValueError("CoDaPO requires stable task and question identities")
            question_by_task = {}
            question_by_group = {}
            for task, key, group in zip(task_ids[real], keys[real], groups[real], strict=True):
                if not isinstance(key, str) or not key or not isinstance(task, str) or not task:
                    raise ValueError("CoDaPO requires nonempty task and question identities")
                if question_by_task.setdefault(task, key) != key:
                    raise ValueError("CoDaPO task mapped to different questions within a batch")
                if question_by_group.setdefault(group, key) != key:
                    raise ValueError("CoDaPO group spans different questions")
            selected = select_codapo_top_questions(weights, groups, self.config.percentile)
            self.selection = question_by_task, {question_by_group[group] for group in selected}
            metrics["episode/codapo_selected_count"] = len(selected)
        return data

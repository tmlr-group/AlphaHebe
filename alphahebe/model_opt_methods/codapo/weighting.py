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

"""CoDaWeighting ported from AlphaApollo PR #122."""

from collections import defaultdict

import numpy as np
import torch


def codapo_advantages(
    token_level_rewards: torch.Tensor,
    response_mask: torch.Tensor,
    log_probs: torch.Tensor,
    index: np.ndarray,
    outcome_scores: torch.Tensor,
    epsilon: float = 1e-6,
    norm_adv_by_std_in_grpo: bool = True,
    weight_offset: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Preserve the v2 math and use terminal success for group accuracy."""
    scores = token_level_rewards.sum(dim=-1)
    acc_scores = outcome_scores.to(device=scores.device, dtype=scores.dtype)

    id2score = defaultdict(list)
    id2acc_score = defaultdict(list)
    id2mean = {}
    id2std = {}
    id2accuracy = {}
    response_avg_log_probs = {}  # average valid-token log_prob per response
    prompt_avg_log_probs = {}  # average response log_prob per prompt group

    with torch.no_grad():
        bsz = scores.shape[0]

        for i in range(bsz):
            masked_log_probs = log_probs[i] * response_mask[i]
            valid_token_count = response_mask[i].sum().item()
            if valid_token_count > 0:
                response_avg_log_probs[i] = masked_log_probs.sum().item() / valid_token_count
            else:
                response_avg_log_probs[i] = 0.0

        for i in range(bsz):
            id2score[index[i]].append(scores[i])
            id2acc_score[index[i]].append(acc_scores[i])

        id2response_indices = defaultdict(list)
        for i in range(bsz):
            id2response_indices[index[i]].append(i)

        for idx in id2score:
            if len(id2score[idx]) == 1:
                id2mean[idx] = torch.tensor(0.0)
                id2std[idx] = torch.tensor(1.0)
                acc_val = id2acc_score[idx][0].item()
                id2accuracy[idx] = 1.0 if acc_val == 1.0 else 0.0
            elif len(id2score[idx]) > 1:
                scores_tensor = torch.stack(id2score[idx])
                id2mean[idx] = torch.mean(scores_tensor)
                id2std[idx] = torch.std(scores_tensor)
                acc_tensor = torch.stack(id2acc_score[idx])
                correct_count = (acc_tensor == 1.0).sum().item()
                total_count = len(id2acc_score[idx])
                id2accuracy[idx] = correct_count / total_count
            else:
                raise ValueError(f"no score in prompt index: {idx}")

            response_log_probs_list = [response_avg_log_probs[i] for i in id2response_indices[idx]]
            if len(response_log_probs_list) > 0:
                prompt_avg_log_probs[idx] = sum(response_log_probs_list) / len(
                    response_log_probs_list
                )
            else:
                prompt_avg_log_probs[idx] = 0.0

        weights = torch.zeros(bsz, device=scores.device, dtype=scores.dtype)

        for i in range(bsz):
            if norm_adv_by_std_in_grpo:
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            else:
                scores[i] = scores[i] - id2mean[index[i]]

            # CoDaPO weighting: difficulty (d) * confidence (c)
            acc = id2accuracy[index[i]]
            d = 1 - acc
            d_weight = 1 - 4 * (d - 0.5) ** 2

            prompt_log_prob = prompt_avg_log_probs[index[i]]
            c = torch.exp(torch.tensor(prompt_log_prob)).item()
            c_weight = c

            weight = c_weight * d_weight + weight_offset
            weights[i] = weight
            scores[i] = scores[i] * weight

        scores = scores.unsqueeze(-1) * response_mask

    return scores, scores, weights

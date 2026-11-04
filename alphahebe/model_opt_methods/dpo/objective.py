# Copyright 2026 TMLR Group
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

"""Offline sigmoid DPO and its adjacent chosen/rejected tensor contract."""

from __future__ import annotations

import math
import numbers

import torch
import torch.nn.functional as F


def _validate_objective(beta, label_smoothing, reference_free) -> None:
    if (
        isinstance(beta, bool)
        or not isinstance(beta, numbers.Real)
        or not math.isfinite(beta)
        or beta <= 0
    ):
        raise ValueError(f"beta must be positive and finite, got {beta!r}")
    if (
        isinstance(label_smoothing, bool)
        or not isinstance(label_smoothing, numbers.Real)
        or not math.isfinite(label_smoothing)
        or not 0 <= label_smoothing <= 0.5
    ):
        raise ValueError(f"label_smoothing must be in [0, 0.5], got {label_smoothing!r}")
    if type(reference_free) is not bool:
        raise ValueError("reference_free must be a boolean")


def sequence_logps(
    token_logps: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    average: bool = False,
) -> torch.Tensor:
    """Reduce nested token log-probabilities to one value per sequence.

    verl's LM engine stores at position ``t`` the log-probability of token
    ``t + 1``. Its SFT loss may align a flattened loss mask with ``torch.roll``
    because SFT needs only one batch scalar. DPO needs one value per sequence,
    so each jagged row is reduced independently. The final position is always
    masked explicitly; this matters when left truncation removes the prompt and
    leaves an all-completion mask whose first value is one.

    Args:
        token_logps: Jagged nested tensor ``[batch, j1]`` from the verl engine.
        loss_mask: Jagged nested tensor with the same sequence layout. Prompt
            positions are zero and completion positions are one.
        average: Divide each sequence sum by its completion-token count.

    Returns:
        Dense tensor of shape ``[batch]``.
    """

    if not getattr(token_logps, "is_nested", False):
        raise TypeError("DPO sequence_logps expects a no-padding nested token_logps tensor")
    if not getattr(loss_mask, "is_nested", False):
        raise TypeError("DPO sequence_logps expects a no-padding nested loss_mask tensor")

    logp_rows = token_logps.unbind()
    mask_rows = loss_mask.unbind()
    if len(logp_rows) != len(mask_rows):
        raise ValueError(
            f"token_logps/loss_mask batch mismatch: {len(logp_rows)} != {len(mask_rows)}"
        )
    if not logp_rows:
        raise ValueError("DPO batch must contain at least one sequence")

    values: list[torch.Tensor] = []
    for row_index, (token_logps_i, loss_mask_i) in enumerate(
        zip(logp_rows, mask_rows, strict=True)
    ):
        if token_logps_i.shape != loss_mask_i.shape:
            raise ValueError(
                f"token_logps/loss_mask shape mismatch at row {row_index}: "
                f"{tuple(token_logps_i.shape)} != {tuple(loss_mask_i.shape)}"
            )
        if token_logps_i.numel() == 0:
            raise ValueError(f"DPO sequence {row_index} is empty")

        shifted_mask_i = torch.cat((loss_mask_i[1:], loss_mask_i.new_zeros(1))).to(
            token_logps_i.dtype
        )
        valid_tokens = shifted_mask_i.sum()
        if valid_tokens.detach().item() <= 0:
            raise ValueError(
                f"DPO sequence {row_index} has no completion tokens after causal shift"
            )

        value = (token_logps_i * shifted_mask_i).sum()
        if average:
            value = value / valid_tokens
        values.append(value)

    return torch.stack(values)


def sigmoid_dpo_losses(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    reference_chosen_logps: torch.Tensor,
    reference_rejected_logps: torch.Tensor,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    reference_free: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-pair sigmoid-DPO losses and detached implicit rewards.

    The formula matches ``recipe/spin/core_algos.py::compute_online_dpo_loss``
    before SPIN's final ``mean()`` reduction.
    """

    tensors = (
        policy_chosen_logps,
        policy_rejected_logps,
        reference_chosen_logps,
        reference_rejected_logps,
    )
    if any(tensor.ndim != 1 for tensor in tensors):
        raise ValueError("DPO log-probability inputs must all be rank-1 tensors")
    if len({tuple(tensor.shape) for tensor in tensors}) != 1:
        raise ValueError("DPO policy/reference chosen/rejected tensors must have identical shapes")
    _validate_objective(beta, label_smoothing, reference_free)

    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = reference_chosen_logps - reference_rejected_logps
    if reference_free:
        ref_logratios = torch.zeros_like(pi_logratios)
    logits = pi_logratios - ref_logratios

    losses = -F.logsigmoid(beta * logits) * (1.0 - label_smoothing)
    losses -= F.logsigmoid(-beta * logits) * label_smoothing

    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps).detach()
    return losses, chosen_rewards, rejected_rewards


def _validate_and_split_pairs(
    sequence_values: torch.Tensor,
    pair_ids: torch.Tensor,
    is_chosen: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the adjacent pair contract and return chosen/rejected views."""

    batch_size = sequence_values.shape[0]
    if batch_size == 0 or batch_size % 2:
        raise ValueError(
            f"DPO flattened sequence batch must be non-empty and even, got {batch_size}"
        )
    if pair_ids.shape != (batch_size,) or is_chosen.shape != (batch_size,):
        raise ValueError(
            "pair_id and is_chosen must be rank-1 tensors aligned with the flattened batch"
        )

    paired_ids = pair_ids.reshape(-1, 2)
    if not torch.equal(paired_ids[:, 0], paired_ids[:, 1]):
        raise ValueError("A chosen/rejected pair was split or reordered inside a DPO micro-batch")

    expected = torch.tensor([True, False], dtype=torch.bool, device=is_chosen.device).unsqueeze(0)
    expected = expected.expand(batch_size // 2, -1)
    if not torch.equal(is_chosen.to(torch.bool).reshape(-1, 2), expected):
        raise ValueError("DPO rows must be ordered [chosen, rejected] for every pair")

    return sequence_values[0::2], sequence_values[1::2]


__all__ = ["sequence_logps", "sigmoid_dpo_losses"]

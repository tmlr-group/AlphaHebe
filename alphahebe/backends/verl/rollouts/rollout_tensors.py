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

"""Assemble exact token-native call rows for the pinned verl trainer.

The pure-list row builder preserves native left/right padding, response masks,
position IDs and actual behavior likelihoods. Stacking imports Torch and verl
only at use. Sampling and tool-token classification belong to the producer;
this module neither generates tokens nor reconstructs missing log probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from alphahebe.backends.verl._internal import rollout_tensors as _rollout
from alphahebe.backends.verl._internal.rollout_tensors import (
    OPTIONAL_ROLLOUT_TENSOR_FIELDS,
    REQUIRED_ROLLOUT_TENSOR_FIELDS,
    ROLLOUT_TENSOR_FIELDS,
)


class RolloutTensorError(ValueError):
    """Raised when a rollout row cannot be assembled into verl tensors."""


def build_rollout_row(
    *,
    prompt_ids: Sequence[int],
    response_ids: Sequence[int],
    response_mask: Sequence[int],
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
    response_logprobs: Sequence[float] | None = None,
    reward_score: float | None = None,
) -> dict[str, list[float]]:
    """Pad one trajectory into a rollout row, keeping tool tokens out of the loss mask."""
    return _rollout.build_rollout_row(
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
        pad_token_id=pad_token_id,
        response_logprobs=response_logprobs,
        reward_score=reward_score,
        error_type=RolloutTensorError,
    )


@dataclass(frozen=True)
class TurnSegment:
    """One contiguous span of a multi-turn trajectory's response side.

    ``trainable`` is True for model-generated tokens (mask 1) and False for
    inserted tool/observation tokens (mask 0). A non-trainable span carries no
    policy logprobs; they are filled with 0.0 and excluded from loss by the mask,
    matching verl's ``response_mask``.
    """

    token_ids: Sequence[int]
    trainable: bool
    logprobs: Sequence[float] | None = None

    def __post_init__(self) -> None:
        _rollout.validate_turn_segment(self.trainable, self.logprobs, error_type=RolloutTensorError)


def assemble_trajectory_row(
    prompt_ids: Sequence[int],
    segments: Sequence[TurnSegment],
    *,
    prompt_length: int,
    response_length: int,
    pad_token_id: int,
    reward_score: float | None = None,
) -> dict[str, list[float]]:
    """Assemble assistant and tool segments into one padded rollout row."""
    return _rollout.assemble_trajectory_row(
        prompt_ids,
        segments,
        prompt_length=prompt_length,
        response_length=response_length,
        pad_token_id=pad_token_id,
        reward_score=reward_score,
        error_type=RolloutTensorError,
    )


def stack_to_dataproto(
    rows: Sequence[dict[str, list[float]]],
    *,
    provenances: Sequence[Any] | None = None,
    non_tensors: dict[str, Any] | None = None,
    meta_info: dict[str, Any] | None = None,
    dataproto_class: type[Any] | None = None,
) -> Any:
    """Batch rollout rows and optional provenance, loading Torch and verl on demand."""
    return _rollout.stack_to_dataproto(
        rows,
        provenances=provenances,
        non_tensors=non_tensors,
        meta_info=meta_info,
        dataproto_class=dataproto_class,
        error_type=RolloutTensorError,
        invalid_provenance_message="each provenance must be a publication dataclass or a mapping",
    )


__all__ = [
    "OPTIONAL_ROLLOUT_TENSOR_FIELDS",
    "REQUIRED_ROLLOUT_TENSOR_FIELDS",
    "ROLLOUT_TENSOR_FIELDS",
    "RolloutTensorError",
    "TurnSegment",
    "assemble_trajectory_row",
    "build_rollout_row",
    "stack_to_dataproto",
]

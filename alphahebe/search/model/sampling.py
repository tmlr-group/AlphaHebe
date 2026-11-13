"""Exact sampled-token records crossing the sampling/training boundary.

These records validate supplied identities and completeness, not a provider's
honesty. The Diana adapter must attest them against the actually loaded model
and the native generation response before a trainer may consume the batch.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from alphahebe.artifacts.model.checkpoint import PolicyIdentity


def _nonempty(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _integer(value: object, minimum: int, name: str) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    """Hebe-owned task/group/policy selection for one bounded sampling round."""

    round_id: str
    policy: PolicyIdentity
    task_ids: tuple[str, ...]
    group_size: int
    max_new_tokens: int
    temperature: float
    seed: int

    def __post_init__(self) -> None:
        _nonempty(self.round_id, "round_id")
        if not isinstance(self.policy, PolicyIdentity):
            raise TypeError("policy must be a PolicyIdentity")
        if not isinstance(self.task_ids, (tuple, list)) or not self.task_ids:
            raise ValueError("task_ids must be a nonempty sequence")
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        for task_id in self.task_ids:
            _nonempty(task_id, "task_id")
        if len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids must be unique")
        _integer(self.group_size, 1, "group_size")
        _integer(self.max_new_tokens, 1, "max_new_tokens")
        _integer(self.seed, 0, "seed")
        if (
            type(self.temperature) not in (int, float)
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("temperature must be positive and finite")


@dataclass(frozen=True, slots=True)
class TokenTurn:
    """Native token IDs and response-aligned training information for one call.

    Context/tool observations belong in prompt_token_ids. response_mask identifies
    trainable response tokens; behavior_log_probs, when supplied, describe the
    actual sampling distribution rather than a later re-tokenization of text.
    """

    prompt_token_ids: tuple[int, ...]
    response_token_ids: tuple[int, ...]
    response_mask: tuple[int, ...]
    behavior_log_probs: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name in ("prompt_token_ids", "response_token_ids", "response_mask"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError(f"{name} must be a nonempty sequence")
            object.__setattr__(self, name, tuple(values))
            for value in values:
                _integer(value, 0, name)
        if len(self.response_mask) != len(self.response_token_ids):
            raise ValueError("response_mask must align with response_token_ids")
        if set(self.response_mask) - {0, 1} or not any(self.response_mask):
            raise ValueError("response_mask must be binary with a trainable token")
        if self.behavior_log_probs is not None:
            values = self.behavior_log_probs
            if not isinstance(values, (tuple, list)) or len(values) != len(self.response_mask):
                raise ValueError("behavior_log_probs must align with response_token_ids")
            if any(
                type(value) not in (int, float) or not math.isfinite(value) or value > 0
                for value in values
            ):
                raise ValueError("behavior_log_probs must be finite nonpositive numbers")
            object.__setattr__(self, "behavior_log_probs", tuple(values))


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """One complete scored sample; failures must not be replaced by invented rows."""

    round_id: str
    task_id: str
    sample_index: int
    policy: PolicyIdentity
    turns: tuple[TokenTurn, ...]
    reward: float
    success: bool | None = None

    def __post_init__(self) -> None:
        _nonempty(self.round_id, "round_id")
        _nonempty(self.task_id, "task_id")
        _integer(self.sample_index, 0, "sample_index")
        if not isinstance(self.policy, PolicyIdentity):
            raise TypeError("policy must be a PolicyIdentity")
        if not isinstance(self.turns, (tuple, list)) or not self.turns:
            raise ValueError("turns must be a nonempty sequence")
        if any(not isinstance(turn, TokenTurn) for turn in self.turns):
            raise TypeError("turns must contain TokenTurn records")
        object.__setattr__(self, "turns", tuple(self.turns))
        if type(self.reward) not in (int, float) or not math.isfinite(self.reward):
            raise ValueError("reward must be a finite number")
        if self.success is not None and type(self.success) is not bool:
            raise ValueError("success must be an explicit boolean or absent")


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    """Complete, single-policy groups. Task order is not a grouping authority."""

    plan: SamplingPlan
    samples: tuple[TrainingSample, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.plan, SamplingPlan):
            raise TypeError("plan must be a SamplingPlan")
        if not isinstance(self.samples, (tuple, list)):
            raise TypeError("samples must be a sequence")
        object.__setattr__(self, "samples", tuple(self.samples))
        actual = set()
        for sample in self.samples:
            if not isinstance(sample, TrainingSample):
                raise TypeError("samples must contain TrainingSample records")
            if sample.round_id != self.plan.round_id or sample.policy != self.plan.policy:
                raise ValueError("sample round/policy identity does not match sampling plan")
            identity = (sample.task_id, sample.sample_index)
            if identity in actual:
                raise ValueError("duplicate task/sample identity")
            actual.add(identity)
            if any(
                len(turn.response_token_ids) > self.plan.max_new_tokens for turn in sample.turns
            ):
                raise ValueError("response exceeds sampling plan's per-call token limit")
        expected = {
            (task_id, index)
            for task_id in self.plan.task_ids
            for index in range(self.plan.group_size)
        }
        if actual != expected:
            raise ValueError("incomplete or unexpected task/sample groups")

    def validate_for(self, algorithm: str) -> None:
        if algorithm not in {"sft", "grpo", "codapo", "rewardflow", "opd"}:
            raise ValueError(
                "supported training algorithms are sft, grpo, codapo, rewardflow and opd"
            )
        if algorithm != "sft":
            if algorithm == "codapo" and any(sample.success is None for sample in self.samples):
                raise ValueError("CoDaPO requires explicit terminal task success")
            if self.plan.group_size < 2:
                raise ValueError("GRPO requires at least two samples per task")
            if any(
                turn.behavior_log_probs is None for sample in self.samples for turn in sample.turns
            ):
                raise ValueError("GRPO requires native behavior log probabilities")

        if algorithm == "rewardflow" and any(sample.success is None for sample in self.samples):
            raise ValueError("RewardFlow requires explicit task success for every trajectory")

    def to_dict(self) -> dict:
        return {"schema": "alphahebe.training-batch.v2", **asdict(self)}

    @classmethod
    def from_dict(cls, value: dict) -> TrainingBatch:
        if set(value) != {"schema", "plan", "samples"} or value["schema"] not in {
            "alphahebe.training-batch.v1",
            "alphahebe.training-batch.v2",
        }:
            raise ValueError("unsupported training batch schema")
        plan = dict(value["plan"])
        plan["policy"] = PolicyIdentity(**plan["policy"])
        samples = []
        for record in value["samples"]:
            sample = dict(record)
            sample["policy"] = PolicyIdentity(**sample["policy"])
            sample["turns"] = tuple(TokenTurn(**turn) for turn in sample["turns"])
            samples.append(TrainingSample(**sample))
        return cls(SamplingPlan(**plan), tuple(samples))

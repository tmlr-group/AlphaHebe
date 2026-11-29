"""Provider-neutral requests and attested checkpoint results for model optimization."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Protocol

from alphahebe._internal.immutable import freeze_mapping
from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint, PolicyIdentity
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.opd.config import OPDConfig
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig
from alphahebe.optimization.methods.model.sft.selection import SFTSelection


@dataclass(frozen=True, slots=True)
class ModelSearchBudget:
    """Cumulative dispatched jobs/steps and authorized search measurements.

    Trainer identities separately bind GPU allocation and each job's timeout.
    Interrupted/failed dispatches retain their reservation; they are not free retries.
    """

    max_training_jobs: int
    max_training_steps: int
    max_evaluations: int

    def __post_init__(self):
        for name in ("max_training_jobs", "max_training_steps", "max_evaluations"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class ModelTrainingRequest:
    algorithm: str
    checkpoint: ModelCheckpoint
    sampling: SamplingPlan
    total_steps: int
    learning_rate: float
    micro_batch_size: int
    max_prompt_tokens: int
    data_selection: SFTSelection | None = None
    lora: tuple[int, int] | None = None
    max_rollout_logprob_error: float = 0.05
    replay_rollout_routes: bool = False
    codapo: CoDaPOConfig | None = None
    rewardflow: RewardFlowConfig | None = None
    opd: OPDConfig | None = None

    def __post_init__(self):
        if self.algorithm not in {"sft", "grpo", "codapo", "rewardflow", "opd"}:
            raise ValueError(
                "supported training algorithms are sft, grpo, codapo, rewardflow and opd"
            )
        if self.algorithm == "codapo":
            if not isinstance(self.codapo, CoDaPOConfig):
                raise ValueError("CoDaPO requires explicit codapo options")
        elif self.codapo is not None:
            raise ValueError("codapo options require the codapo algorithm")
        for method, config_type in (("rewardflow", RewardFlowConfig), ("opd", OPDConfig)):
            config = getattr(self, method)
            if self.algorithm == method:
                if not isinstance(config, config_type):
                    raise TypeError(f"{method} requires its explicit typed configuration")
            elif config is not None:
                raise ValueError(f"{method} configuration requires algorithm={method}")
        if not isinstance(self.checkpoint, ModelCheckpoint) or not isinstance(
            self.sampling, SamplingPlan
        ):
            raise TypeError("training requires a ModelCheckpoint and SamplingPlan")
        if self.sampling.policy != self.checkpoint.policy:
            raise ValueError("sampling policy differs from training checkpoint")
        if self.opd is not None:
            self.opd.validate_student(self.checkpoint)
            if self.lora is not None:
                raise ValueError("native colocated OPD requires full-parameter student training")
        for name in ("total_steps", "micro_batch_size", "max_prompt_tokens"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.algorithm == "codapo" and self.total_steps % 2:
            raise ValueError("CoDaPO requires complete pairs of optimizer steps")
        if (
            type(self.learning_rate) not in (int, float)
            or not math.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")
        if self.lora is not None and (
            len(self.lora) != 2 or any(type(value) is not int or value < 1 for value in self.lora)
        ):
            raise ValueError("lora must be a (rank, alpha) pair of positive integers")
        if (
            type(self.max_rollout_logprob_error) not in (int, float)
            or not math.isfinite(self.max_rollout_logprob_error)
            or self.max_rollout_logprob_error <= 0
        ):
            raise ValueError("max_rollout_logprob_error must be positive and finite")
        if self.algorithm == "sft" and self.max_rollout_logprob_error != 0.05:
            raise ValueError("max_rollout_logprob_error only applies to on-policy training")
        if type(self.replay_rollout_routes) is not bool:
            raise ValueError("replay_rollout_routes must be boolean")
        if self.algorithm not in {"grpo", "codapo"} and self.replay_rollout_routes:
            raise ValueError("rollout router replay only applies to on-policy training")
        if self.algorithm != "sft" and self.sampling.group_size < 2:
            raise ValueError(f"{self.algorithm.upper()} requires multiple samples per group")
        if self.algorithm == "sft" and not isinstance(self.data_selection, SFTSelection):
            raise ValueError("SFT requires an explicit data_selection policy")
        if self.algorithm != "sft" and self.data_selection is not None:
            raise ValueError(f"SFT data_selection must not filter {self.algorithm.upper()} groups")
        if (
            self.algorithm != "sft"
            and len(self.sampling.task_ids) * self.sampling.group_size % self.micro_batch_size
        ):
            raise ValueError("full sampling batch must divide into microbatches")

    def to_dict(self) -> dict:
        value = asdict(self)
        # Preserve historical SFT/GRPO request bytes and digests.
        for method in ("codapo", "rewardflow", "opd"):
            if value[method] is None:
                del value[method]
        return value

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest()

    @classmethod
    def from_dict(cls, value: dict) -> ModelTrainingRequest:
        value = dict(value)
        value["checkpoint"] = ModelCheckpoint.from_dict(value["checkpoint"])
        plan = dict(value["sampling"])
        plan["policy"] = PolicyIdentity(**plan["policy"])
        value["sampling"] = SamplingPlan(**plan)
        if value.get("data_selection") is not None:
            value["data_selection"] = SFTSelection(**value["data_selection"])
        if value.get("codapo") is not None:
            value["codapo"] = CoDaPOConfig(**value["codapo"])
        if value.get("lora") is not None:
            value["lora"] = tuple(value["lora"])
        if value.get("rewardflow") is not None:
            value["rewardflow"] = RewardFlowConfig(**value["rewardflow"])
        if value.get("opd") is not None:
            value["opd"] = OPDConfig.from_dict(value["opd"])
        return cls(**value)


@dataclass(frozen=True, slots=True)
class TrainingCheckpoint:
    step: int
    checkpoint: ModelCheckpoint

    def __post_init__(self):
        if type(self.step) is not int or self.step < 1:
            raise ValueError("checkpoint step must be positive")
        if not isinstance(self.checkpoint, ModelCheckpoint):
            raise TypeError("checkpoint must be ModelCheckpoint")


@dataclass(frozen=True, slots=True)
class TrainingCost:
    """Job wall time and observed sampling usage; None means not measured.

    Tokens/calls cover sampling, not optimizer passes or provider billing.
    Keep ExecutionCost's field names without its zero-as-default semantics.
    """

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model_calls: int | None = None
    tool_calls: int | None = None
    wall_seconds: float | None = None

    def __post_init__(self):
        for name in ("prompt_tokens", "completion_tokens", "model_calls", "tool_calls"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None")
        value = self.wall_seconds
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError("wall_seconds must be finite and non-negative or None")


@dataclass(frozen=True, slots=True)
class ModelTrainingResult:
    request_digest: str
    checkpoints: tuple[TrainingCheckpoint, ...]
    receipt_path: str
    receipt_sha256: str
    provenance: Mapping[str, object]
    retained_files: tuple[CheckpointFile, ...] = ()
    cost: TrainingCost = field(default_factory=TrainingCost)

    def __post_init__(self):
        if not isinstance(self.cost, TrainingCost):
            raise TypeError("training cost must be TrainingCost")
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        if not self.checkpoints or any(
            not isinstance(item, TrainingCheckpoint) for item in self.checkpoints
        ):
            raise ValueError("training must return actual checkpoint records")
        steps = [item.step for item in self.checkpoints]
        if steps != sorted(set(steps)):
            raise ValueError("checkpoint steps must be unique and increasing")
        object.__setattr__(self, "provenance", freeze_mapping(self.provenance))
        object.__setattr__(self, "retained_files", tuple(self.retained_files))
        if any(not isinstance(item, CheckpointFile) for item in self.retained_files):
            raise TypeError("retained training files must use checksummed file records")

    def verify(self, request: ModelTrainingRequest) -> None:
        self._verify_receipt(request)
        for item in self.checkpoints:
            item.checkpoint.verify()

    def resolve(self, request: ModelTrainingRequest) -> None:
        self._verify_receipt(request)
        for item in self.checkpoints:
            item.checkpoint.resolve_directory()

    def _verify_receipt(self, request: ModelTrainingRequest) -> None:
        from pathlib import Path

        if (
            self.request_digest != request.digest
            or self.checkpoints[-1].step != request.total_steps
        ):
            raise ValueError("training result does not complete the requested job")
        receipt = Path(self.receipt_path)
        if not receipt.is_absolute() or receipt.is_symlink() or not receipt.is_file():
            raise ValueError("training receipt must be an absolute regular file")
        if hashlib.sha256(receipt.read_bytes()).hexdigest() != self.receipt_sha256:
            raise ValueError("training receipt no longer matches its digest")
        for item in self.retained_files:
            path = receipt.parent / item.path
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(receipt.parent.resolve())
            ):
                raise ValueError("retained training file is missing or outside its job")
            if (
                path.stat().st_size != item.size
                or hashlib.sha256(path.read_bytes()).hexdigest() != item.sha256
            ):
                raise ValueError("retained training file differs from its receipt")


class ModelTrainer(Protocol):
    @property
    def public_identity(self) -> Mapping[str, object]: ...

    def train(self, request: ModelTrainingRequest, *, job_id: str) -> ModelTrainingResult: ...

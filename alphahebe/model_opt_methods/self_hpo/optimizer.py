"""Bind the first Self-HPO round without launching a model or a trainer."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.search.model.sampling import TrainingBatch
from alphahebe.search.model.training import ModelTrainingRequest


def _names(values, label, *, required=False):
    if not isinstance(values, (tuple, list)) or (required and not values):
        raise ValueError(f"{label} requires a {'nonempty ' if required else ''}sequence")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must not contain duplicates")
    return tuple(values)


@dataclass(frozen=True, slots=True)
class SelfHPOOptimizer:
    """Validated inputs only; registry resolution does not imply H/P execution."""

    request: ModelTrainingRequest
    harness: ModelHarnessConfig
    search_task_ids: tuple[str, ...]
    mutable_fields: tuple[str, ...]
    validation_task_ids: tuple[str, ...] = ()
    test_task_ids: tuple[str, ...] = ()

    method_id = "self_hpo"

    def __post_init__(self):
        if not isinstance(self.request, ModelTrainingRequest):
            raise TypeError("request must be a ModelTrainingRequest")
        if self.request.algorithm != "grpo":
            raise ValueError("initial Self-HPO binding requires GRPO")
        if not isinstance(self.harness, ModelHarnessConfig):
            raise TypeError("harness must be a ModelHarnessConfig")
        for name in (
            "search_task_ids",
            "mutable_fields",
            "validation_task_ids",
            "test_task_ids",
        ):
            object.__setattr__(
                self,
                name,
                _names(
                    getattr(self, name),
                    name,
                    required=name in {"search_task_ids", "mutable_fields"},
                ),
            )
        training = set(self.request.sampling.task_ids)
        search = set(self.search_task_ids)
        validation = set(self.validation_task_ids)
        testing = set(self.test_task_ids)
        if not search <= training:
            raise ValueError("initial H-step search tasks must be a subset of training tasks")
        if (training | search) & (validation | testing) or validation & testing:
            raise ValueError(
                "validation/test tasks must be disjoint from training/search and each other"
            )
        if set(self.mutable_fields) - set(self.harness.config):
            raise ValueError("mutable_fields must reference existing harness configuration fields")
        self.request.checkpoint.verify()

    def prepare_inputs(self) -> dict:
        """Return detached identities, not proof of runtime harness compatibility."""
        self.request.checkpoint.verify()
        return {
            "schema": "alphahebe.self-hpo-inputs.v1",
            "method": self.method_id,
            "status": "bound",
            "policy": asdict(self.request.checkpoint.policy),
            "harness": asdict(self.harness),
            "harness_digest": self.harness.digest,
            "request": asdict(self.request),
            "request_digest": self.request.digest,
            "search_task_ids": list(self.search_task_ids),
            "validation_task_ids": list(self.validation_task_ids),
            "test_task_ids": list(self.test_task_ids),
            "mutable_fields": list(self.mutable_fields),
        }

    def verify_sampling(self, batch: TrainingBatch, *, harness_digest: str) -> dict:
        """Verify a trusted Diana sampler's batch; never attest arbitrary text traces."""
        self.request.checkpoint.verify()
        if not isinstance(batch, TrainingBatch):
            raise TypeError("sampling must return a native TrainingBatch")
        if harness_digest != self.harness.digest:
            raise ValueError("sampling harness differs from the bound harness")
        if batch.plan != self.request.sampling:
            raise ValueError("sampling plan differs from the bound policy/tasks/settings")
        batch.validate_for("grpo")
        return {
            "status": "sampling_verified",
            "samples": len(batch.samples),
            "turns": sum(len(sample.turns) for sample in batch.samples),
            "response_tokens": sum(
                len(turn.response_token_ids) for sample in batch.samples for turn in sample.turns
            ),
            "policy": asdict(batch.plan.policy),
            "harness_digest": harness_digest,
        }

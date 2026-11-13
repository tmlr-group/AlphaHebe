"""Single frozen teacher and native k1 online policy distillation settings."""

from __future__ import annotations

import math
from dataclasses import dataclass

from alphahebe.artifacts.model import ModelCheckpoint


@dataclass(frozen=True, slots=True)
class OPDConfig:
    teacher: ModelCheckpoint
    teacher_replicas: int
    teacher_tensor_parallel_size: int = 1
    teacher_max_model_len: int | None = None
    teacher_gpu_memory_utilization: float = 0.25
    student_gpu_memory_utilization: float = 0.4
    use_task_rewards: bool = False
    distillation_loss_coef: float = 1.0
    max_inflight_requests: int = 16
    phase_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not isinstance(self.teacher, ModelCheckpoint):
            raise TypeError("OPD teacher must be a ModelCheckpoint")
        for name in ("teacher_replicas", "teacher_tensor_parallel_size", "max_inflight_requests"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"OPD {name} must be a positive integer")
        if self.teacher_max_model_len is not None and (
            type(self.teacher_max_model_len) is not int or self.teacher_max_model_len < 2
        ):
            raise ValueError("OPD teacher_max_model_len must leave room for a generated token")
        if type(self.use_task_rewards) is not bool:
            raise ValueError("OPD use_task_rewards must be boolean")
        for name in (
            "teacher_gpu_memory_utilization",
            "student_gpu_memory_utilization",
            "distillation_loss_coef",
            "phase_timeout_seconds",
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"OPD {name} must be positive and finite")
        if self.teacher_gpu_memory_utilization + self.student_gpu_memory_utilization >= 1:
            raise ValueError("OPD teacher and student memory fractions must sum to less than one")
        if not self.use_task_rewards and self.distillation_loss_coef != 1.0:
            raise ValueError("OPD distillation_loss_coef applies only with task rewards")

    @classmethod
    def from_dict(cls, value: dict) -> OPDConfig:
        return cls(**{**value, "teacher": ModelCheckpoint.from_dict(value["teacher"])})

    def validate_student(self, student: ModelCheckpoint) -> None:
        if (student.policy.tokenizer_digest, student.policy.chat_template_digest) != (
            self.teacher.policy.tokenizer_digest,
            self.teacher.policy.chat_template_digest,
        ):
            raise ValueError("OPD requires identical student and teacher tokenizer/template files")

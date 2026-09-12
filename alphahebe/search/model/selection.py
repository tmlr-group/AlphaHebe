"""Whole-trajectory SFT selection; never relax the original sampling contract.

The frozen dataset retains its complete source batch and a recomputable decision
manifest. It is private training data, not public optimizer feedback. GRPO must
continue consuming complete TrainingBatch groups, not this selected dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass

from alphahebe.search.model.sampling import TrainingBatch, TrainingSample


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class SFTSelection:
    policy: str
    score_threshold: float | None = None
    top_k_per_task: int | None = None
    min_selected_trajectories: int = 1
    on_insufficient: str = "fail"

    def __post_init__(self):
        if self.policy not in {"all_valid", "success_only", "score_threshold"}:
            raise ValueError("unknown SFT selection policy")
        if self.policy == "score_threshold":
            if type(self.score_threshold) not in (int, float) or not math.isfinite(
                self.score_threshold
            ):
                raise ValueError("score_threshold policy requires a finite threshold")
        elif self.score_threshold is not None:
            raise ValueError("score_threshold is only valid for its named policy")
        for name in ("top_k_per_task", "min_selected_trajectories"):
            value = getattr(self, name)
            if name == "top_k_per_task" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.on_insufficient != "fail":
            raise ValueError("insufficient SFT data must fail; automatic fallback is unsupported")


@dataclass(frozen=True, slots=True)
class SFTDataset:
    source: TrainingBatch
    selection: SFTSelection
    scoring_digest: str

    def __post_init__(self):
        if not isinstance(self.source, TrainingBatch) or not isinstance(
            self.selection, SFTSelection
        ):
            raise TypeError("SFT dataset requires a complete source batch and selection policy")
        self.source.validate_for("sft")
        if not isinstance(self.scoring_digest, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.scoring_digest
        ):
            raise ValueError("SFT selection requires the bound training scorer digest")
        if self.selection.policy == "success_only" and any(
            sample.success is None for sample in self.source.samples
        ):
            raise ValueError("success_only requires explicit scorer success for every trajectory")

    @property
    def decisions(self) -> tuple[dict, ...]:
        # Sampling completion order must not change dataset ordering or top-k ties.
        samples = sorted(
            self.source.samples, key=lambda sample: (sample.task_id, sample.sample_index)
        )
        reasons = {}
        for sample in samples:
            key = (sample.task_id, sample.sample_index)
            reasons[key] = (
                "not_successful"
                if self.selection.policy == "success_only" and not sample.success
                else "below_score_threshold"
                if self.selection.policy == "score_threshold"
                and sample.reward < self.selection.score_threshold
                else "selected"
            )
        if self.selection.top_k_per_task is not None:
            for task in self.source.plan.task_ids:
                eligible = sorted(
                    (
                        s
                        for s in samples
                        if s.task_id == task and reasons[(task, s.sample_index)] == "selected"
                    ),
                    key=lambda s: (-s.reward, s.sample_index),
                )
                for sample in eligible[self.selection.top_k_per_task :]:
                    reasons[(task, sample.sample_index)] = "outside_top_k"
        return tuple(
            {
                "round_id": sample.round_id,
                "task_id": sample.task_id,
                "sample_index": sample.sample_index,
                "trajectory_digest": _digest(asdict(sample)),
                "score": sample.reward,
                "success": sample.success,
                "accepted": reasons[(sample.task_id, sample.sample_index)] == "selected",
                "reason": reasons[(sample.task_id, sample.sample_index)],
            }
            for sample in samples
        )

    @property
    def samples(self) -> tuple[TrainingSample, ...]:
        by_id = {(s.task_id, s.sample_index): s for s in self.source.samples}
        return tuple(
            by_id[(item["task_id"], item["sample_index"])]
            for item in self.decisions
            if item["accepted"]
        )

    @property
    def manifest(self) -> dict:
        selected = self.samples
        return {
            "schema": "alphahebe.sft-selection.v1",
            "unit": "trajectory",
            "source_batch_digest": _digest(self.source.to_dict()),
            "scoring_digest": self.scoring_digest,
            "selection": asdict(self.selection),
            "decisions": list(self.decisions),
            "selected_count": len(selected),
            "selected_turn_count": sum(len(sample.turns) for sample in selected),
            "selected_digest": _digest([asdict(sample) for sample in selected]),
            "status": "ready"
            if len(selected) >= self.selection.min_selected_trajectories
            else "insufficient",
        }

    def require_trainable(self) -> None:
        if self.manifest["status"] != "ready":
            raise ValueError("insufficient selected SFT trajectories; inspect selection.json")

    def to_dict(self) -> dict:
        return {
            "schema": "alphahebe.sft-dataset.v1",
            "source": self.source.to_dict(),
            "manifest": self.manifest,
        }

    @classmethod
    def from_dict(cls, value: dict) -> SFTDataset:
        if (
            set(value) != {"schema", "source", "manifest"}
            or value["schema"] != "alphahebe.sft-dataset.v1"
        ):
            raise ValueError("SFT trainer requires a frozen selected dataset, not a raw batch")
        manifest = value["manifest"]
        result = cls(
            TrainingBatch.from_dict(value["source"]),
            SFTSelection(**manifest["selection"]),
            manifest["scoring_digest"],
        )
        if _digest(result.manifest) != _digest(manifest):
            raise ValueError("SFT selection manifest differs from its source/policy")
        result.require_trainable()
        return result

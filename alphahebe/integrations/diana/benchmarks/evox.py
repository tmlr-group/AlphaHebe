"""Adapt EvoX evaluation assets and authorized optimizer feedback."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from alphahebe.integrations.diana.optimization.search_feedback import TrainingFeedback

_TASK_PATHS = {
    "source_repository",
    "seed_file",
    "evaluator_file",
    "evaluator_tree",
    "official_config",
    "arc_support_evaluator_file",
}
_BINDING_PATHS = {"evaluator_file", "evaluator_tree", "arc_support_evaluator_file"}


def resolve_native_path(value, base):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Native recipe paths must be nonempty strings")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else base / path).resolve())


def resolve_catalog_task(task, base):
    """Only execution-owned paths are resolved; descriptive metadata is not a knob."""
    task = copy.deepcopy(task)
    for key in _TASK_PATHS:
        if key in task:
            task[key] = resolve_native_path(task[key], base)
    task["helper_files"] = {
        key: resolve_native_path(value, base) for key, value in task.get("helper_files", {}).items()
    }

    def binding(value):
        for key in _BINDING_PATHS:
            if key in value:
                value[key] = resolve_native_path(value[key], base)
        if "data_files" in value:
            value["data_files"] = {
                resolve_native_path(key, base): sha for key, sha in value["data_files"].items()
            }
        for key in ("DATA_ROOT", "ARC_TASK_FILE"):
            if key in value.get("evaluator_env", {}):
                setting = value["evaluator_env"][key]
                if key == "ARC_TASK_FILE" and setting in {"training", "evaluation"}:
                    continue
                value["evaluator_env"][key] = resolve_native_path(setting, base)

    binding(task)
    for value in task.get("mode_bindings", {}).values():
        binding(value)
    return task


class EvoXTrainingFeedback(TrainingFeedback):
    """Project training metrics and candidate verdicts, not evaluator internals.

    This adapter deliberately does not expose arbitrary scorer metadata,
    evaluator paths, ground truth, credentials, or protected promotion results.
    """

    def __init__(self, collector, executor, *, metric_keys=("combined_score", "validity")):
        super().__init__(collector, executor)
        if executor.envelope.configuration["scorer_name"] not in {
            "evox_problems",
            "circle_packing_container",
            "evox_native",
        }:
            raise ValueError("EvoX training projection requires its declared scorer")
        if (
            not isinstance(metric_keys, tuple)
            or any(not isinstance(key, str) or not key for key in metric_keys)
            or len(set(metric_keys)) != len(metric_keys)
        ):
            raise ValueError("metric_keys must be a tuple of unique non-empty strings")
        self.metric_keys = metric_keys

    @property
    def identity(self):
        return {
            "schema": "alphahebe.evox-training-feedback.v3",
            "authority": "search",
            "record_fields": [
                "task_id",
                "sample_index",
                "problem",
                "predicted",
                "score",
                "correct",
            ],
            "scorer_metric_keys": list(self.metric_keys),
            "candidate_error": "authorized_training_verdict",
            "candidate_error_truncated": "explicit_verdict_excerpt_indicator",
            "packing_geometry": "circle_packing_only_finite_centers_26x2_radii_26",
            "ground_truth": "excluded",
            "private_scorer_rationale": "excluded",
        }

    def __call__(self, feedback):
        projected = super().__call__(feedback)
        evidence = self.collector.evidence[feedback.candidate_id]
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        result = json.loads((self.executor.root / reference[8:] / "result.json").read_text())
        examples = []
        evidence_ids = []
        for row in result["records"]:
            evidence_id = f"{reference}/{row['task_id']}/{row.get('sample_index', 0)}"
            evidence_ids.append(evidence_id)
            metadata = row.get("score_metadata", {})
            metrics = {
                key: value
                for key, value in metadata.get("metrics", {}).items()
                if key in self.metric_keys
            }
            if any(
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                for value in metrics.values()
            ):
                raise ValueError("Projected EvoX metrics must be finite numbers")
            candidate_error = metadata.get("candidate_error")
            if candidate_error is not None and not isinstance(candidate_error, str):
                raise ValueError("Candidate verdict must be text or absent")
            packing_geometry = metadata.get("packing_geometry")
            if packing_geometry is not None:
                from alphadiana.benchmarks.circle_packing_container import validated_arrays

                if (
                    self.executor.envelope.configuration["scorer_name"]
                    != "circle_packing_container"
                    or not isinstance(packing_geometry, dict)
                    or set(packing_geometry) != {"centers", "radii"}
                ):
                    raise ValueError("Packing evidence must contain only declared numeric arrays")
                centers, radii = validated_arrays(
                    [packing_geometry["centers"], packing_geometry["radii"], None]
                )
                packing_geometry = {"centers": centers.tolist(), "radii": radii.tolist()}
            examples.append(
                {
                    "evidence_id": evidence_id,
                    "task_id": row["task_id"],
                    "input": row["problem"],
                    "output": row["predicted"],
                    "score": row["score"],
                    "correct": row["correct"],
                    "metrics": metrics,
                    "candidate_error": candidate_error,
                    "candidate_error_truncated": metadata.get("candidate_error_truncated", False),
                    "packing_geometry": packing_geometry,
                }
            )
        return {
            "per_task": projected["per_task"],
            "examples": examples,
            "evidence_ids": evidence_ids,
        }

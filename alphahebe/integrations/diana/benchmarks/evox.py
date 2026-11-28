"""Adapt EvoX evaluation assets and authorized optimizer feedback."""

from __future__ import annotations

import copy
from pathlib import Path

from alphahebe.integrations.diana.optimization.search_feedback import ScoredTrainingFeedback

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


class EvoXTrainingFeedback(ScoredTrainingFeedback):
    """Opt-in EvoX evidence, including validated public circle-packing geometry."""

    def __init__(self, collector, executor, *, metric_keys=("combined_score", "validity")):
        super().__init__(collector, executor, metric_keys=metric_keys)
        if executor.envelope.configuration["scorer_name"] not in {
            "evox_problems",
            "circle_packing_container",
            "evox_native",
        }:
            raise ValueError("EvoX training projection requires its declared scorer")

    @property
    def identity(self):
        return {
            **super().identity,
            "schema": "alphahebe.evox-training-feedback.v3",
            "packing_geometry": "circle_packing_only_finite_centers_26x2_radii_26",
        }

    def _example_metadata(self, metadata):
        projected = super()._example_metadata(metadata)
        packing_geometry = metadata.get("packing_geometry")
        if packing_geometry is not None:
            from alphadiana.benchmarks.skydiscover.circle_packing_container import validated_arrays

            if (
                self.executor.envelope.configuration["scorer_name"] != "circle_packing_container"
                or not isinstance(packing_geometry, dict)
                or set(packing_geometry) != {"centers", "radii"}
            ):
                raise ValueError("Packing evidence must contain only declared numeric arrays")
            centers, radii = validated_arrays(
                [packing_geometry["centers"], packing_geometry["radii"], None]
            )
            packing_geometry = {"centers": centers.tolist(), "radii": radii.tolist()}
        return {**projected, "packing_geometry": packing_geometry}

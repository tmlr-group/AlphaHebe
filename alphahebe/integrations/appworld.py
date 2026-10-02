"""Strict AppWorld result projection, independent of any agent runtime.

Caller-owned official evaluator metadata is the input, not a replacement grader.
Only explicitly authorized train/dev evidence may supply reflection feedback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

MAX_FEEDBACK_CHARS = 4096


def official_result(metadata: Mapping[str, Any]) -> tuple[bool, str, Mapping[str, Any]]:
    split = metadata.get("split")
    evaluation = metadata.get("official_evaluation")
    if split not in {"train", "dev", "test_normal"} or not isinstance(evaluation, Mapping):
        raise ValueError("AppWorld result requires a known split and official evaluation")
    success = evaluation.get("success")
    if not isinstance(success, bool):
        raise ValueError("AppWorld official success must be a boolean")
    return success, split, evaluation


def public_feedback(metadata: Mapping[str, Any], *, authority: str) -> tuple[float, str]:
    success, split, evaluation = official_result(metadata)
    if authority != "search" or split not in {"train", "dev"}:
        raise ValueError("Only authorized search evidence may supply AppWorld feedback")
    counts = []
    for key in ("pass_count", "fail_count"):
        value = evaluation.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"AppWorld {key} must be a non-negative integer")
        counts.append(value)
    lines = [f"Official evaluator: {counts[0]} passed; {counts[1]} failed."]
    error = metadata.get("execution_error")
    if isinstance(error, str) and error.strip():
        lines.append(f"Latest REPL error: {error.strip()}")
    failures = evaluation.get("failures", [])
    if not isinstance(failures, (list, tuple)):
        raise ValueError("AppWorld failures must be a sequence")
    for failure in failures:
        if not isinstance(failure, Mapping):
            continue
        requirement = failure.get("requirement")
        label = failure.get("label")
        if isinstance(requirement, str) and requirement.strip():
            suffix = f" [{label.strip()}]" if isinstance(label, str) and label.strip() else ""
            lines.append(f"Unmet{suffix}: {requirement.strip()}")
    return float(success), "\n".join(lines)[:MAX_FEEDBACK_CHARS]


def aggregate_successes(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """Official task/scenario completion; infrastructure failures are not wrong answers."""
    if not rows:
        raise ValueError("Cannot aggregate an empty AppWorld result set")
    scenarios: dict[str, list[bool]] = {}
    ids: set[str] = set()
    successes = []
    for row in rows:
        task_id, success = row.get("task_id"), row.get("success")
        if not isinstance(task_id, str) or task_id.count("_") != 1 or task_id in ids:
            raise ValueError("AppWorld task IDs must be unique scenario_variant identities")
        scenario, variant = task_id.split("_")
        if not scenario or not variant:
            raise ValueError("AppWorld task identity is incomplete")
        if not isinstance(success, bool):
            raise ValueError("AppWorld success must be a boolean")
        if row.get("environment_failure") or row.get("model_failure"):
            raise ValueError("Infrastructure failure is not a valid AppWorld measurement")
        ids.add(task_id)
        successes.append(success)
        scenarios.setdefault(scenario, []).append(success)
    tgc = round(100.0 * sum(successes) / len(successes), 1)
    sgc = round(100.0 * sum(all(values) for values in scenarios.values()) / len(scenarios), 1)
    return {
        "task_goal_completion": tgc,
        "scenario_goal_completion": sgc,
        "mean_score": round((tgc + sgc) / 2, 2),
        "num_tasks": len(rows),
        "num_scenarios": len(scenarios),
    }

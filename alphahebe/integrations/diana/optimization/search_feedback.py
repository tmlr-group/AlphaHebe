"""Explicit training-only projection of Diana's private result records."""

import json
import re
from collections import defaultdict

FEEDBACK_PROJECTION_VERSION = 3

_MAX_REFLECTION_TRACES = 4
_MAX_PROBLEM_CHARS = 768
_MAX_PREDICTION_CHARS = 1536
_MAX_TRAJECTORY_ITEMS = 2
_MAX_TRAJECTORY_VALUE_CHARS = 384
_TRAJECTORY_FIELDS = ("role", "content", "type", "name", "tool_call_id", "tool_calls")


def _public_value(key, value):
    if key == "tool_calls":
        if not isinstance(value, list) or any(not isinstance(call, dict) for call in value):
            raise ValueError("Malformed Diana tool calls")
        value = [
            {field: call[field] for field in ("id", "tool", "input") if field in call}
            for call in value
        ]
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _clip_text(value, limit):
    if not isinstance(value, str) or len(value) <= limit:
        return value
    marker = f"\n...[optimizer feedback truncated; original chars={len(value)}]...\n"
    retained = limit - len(marker)
    if retained <= 0:
        return marker[:limit]
    head = (retained + 1) // 2
    return value[:head] + marker + value[-(retained - head) :]


def _project_trajectory(value):
    if not isinstance(value, list):
        raise ValueError("Training feedback requires a Diana message list")
    selected = value[:_MAX_TRAJECTORY_ITEMS]
    projected = []
    for item in selected:
        if not isinstance(item, dict):
            raise ValueError("Training feedback requires Diana message objects")
        projected.append(
            {
                key: _clip_text(
                    _public_value(key, item_value),
                    _MAX_TRAJECTORY_VALUE_CHARS,
                )
                for key in _TRAJECTORY_FIELDS
                if (item_value := item.get(key)) is not None
            }
        )
    if len(value) > len(selected):
        projected.append({"omitted_items": len(value) - len(selected)})
    return projected


class TrainingFeedback:
    def __init__(self, collector, executor):
        if collector.authority != "search":
            raise ValueError("Only search executions may supply optimizer feedback")
        self.collector, self.executor = collector, executor

    def _result(self, feedback):
        evidence = self.collector.evidence[feedback.candidate_id]
        if evidence.artifact_digest != feedback.artifact_digest or evidence.score != feedback.score:
            raise ValueError("Feedback differs from its recorded training execution")
        refs = [ref for ref in evidence.trajectory_refs if ref.startswith("diana://")]
        if len(refs) != 1 or not re.fullmatch(r"diana://[a-f0-9]{32}", refs[0]):
            raise ValueError("Training execution has no exact Diana result reference")
        result = json.loads((self.executor.root / refs[0][8:] / "result.json").read_text())
        if result["runtime"] != self.executor.runtime:
            raise ValueError("Training result runtime changed")
        if tuple(float(row["score"]) for row in result["records"]) != evidence.rewards:
            raise ValueError("Training result scores changed")
        return result

    def diagnostic_traces(self, feedback):
        """Read full search records through the canonical public diagnosis projection."""
        from alphahebe.integrations.diana.optimization.diagnosis import diagnostic_traces

        return diagnostic_traces(self._result(feedback)["records"], feedback.candidate_id)

    def __call__(self, feedback):
        return self._project(self._result(feedback))

    def _project(self, result):
        tasks = defaultdict(list)
        traces = []
        records = result["records"]
        for row in records:
            tasks[row["task_id"]].append(float(row["score"]))
            # Never project ground_truth, scorer rationale/metadata, request
            # configuration, credentials, host paths or arbitrary result metadata.
            if len(traces) < _MAX_REFLECTION_TRACES:
                traces.append(
                    {
                        "task_id": row.get("task_id"),
                        "sample_index": row.get("sample_index"),
                        "problem": _clip_text(row.get("problem"), _MAX_PROBLEM_CHARS),
                        "predicted": _clip_text(row.get("predicted"), _MAX_PREDICTION_CHARS),
                        "score": row.get("score"),
                        "trajectory": _project_trajectory(row.get("trajectory")),
                    }
                )
        return {
            "per_task": {task: sum(scores) / len(scores) for task, scores in tasks.items()},
            "traces": traces,
            "projection": {
                "total_traces": len(records),
                "included_traces": len(traces),
                "truncated": len(records) > len(traces)
                or any(
                    isinstance(row.get(field), str) and len(row[field]) > limit
                    for row in records[:_MAX_REFLECTION_TRACES]
                    for field, limit in (
                        ("problem", _MAX_PROBLEM_CHARS),
                        ("predicted", _MAX_PREDICTION_CHARS),
                    )
                )
                or any(
                    not isinstance(row.get("trajectory"), list)
                    or len(row["trajectory"]) > _MAX_TRAJECTORY_ITEMS
                    or any(
                        isinstance(item, dict)
                        and (
                            bool(set(item) - set(_TRAJECTORY_FIELDS))
                            or any(
                                isinstance(item.get(field), str)
                                and len(item[field]) > _MAX_TRAJECTORY_VALUE_CHARS
                                for field in _TRAJECTORY_FIELDS
                            )
                        )
                        for item in row["trajectory"][:_MAX_TRAJECTORY_ITEMS]
                    )
                    for row in records[:_MAX_REFLECTION_TRACES]
                ),
            },
        }

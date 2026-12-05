"""Explicit training-only projection of Diana's private result records."""

import json
import math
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


class ScoredTrainingFeedback(TrainingFeedback):
    """Project authorized scores and diagnostics independently of the benchmark.

    Scorer metadata is private by default. Only the selected numeric metrics and
    the scorer's authorized candidate verdict enter optimizer feedback.
    """

    def __init__(self, collector, executor, *, metric_keys=("combined_score", "validity")):
        super().__init__(collector, executor)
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
            "schema": "alphahebe.scored-training-feedback.v1",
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
            "ground_truth": "excluded",
            "private_scorer_rationale": "excluded",
        }

    def _example_metadata(self, metadata):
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
            raise ValueError("Projected training metrics must be finite numbers")
        candidate_error = metadata.get("candidate_error")
        if candidate_error is not None and not isinstance(candidate_error, str):
            raise ValueError("Candidate verdict must be text or absent")
        return {
            "metrics": metrics,
            "candidate_error": candidate_error,
            "candidate_error_truncated": metadata.get("candidate_error_truncated", False),
        }

    def __call__(self, feedback):
        result = self._result(feedback)
        projected = self._project(result)
        evidence = self.collector.evidence[feedback.candidate_id]
        reference = next(ref for ref in evidence.trajectory_refs if ref.startswith("diana://"))
        examples = []
        evidence_ids = []
        for row in result["records"]:
            evidence_id = f"{reference}/{row['task_id']}/{row.get('sample_index', 0)}"
            evidence_ids.append(evidence_id)
            examples.append(
                {
                    "evidence_id": evidence_id,
                    "task_id": row["task_id"],
                    "input": row["problem"],
                    "output": row["predicted"],
                    "score": row["score"],
                    "correct": row["correct"],
                    **self._example_metadata(row.get("score_metadata", {})),
                }
            )
        return {
            "per_task": projected["per_task"],
            "examples": examples,
            "evidence_ids": evidence_ids,
        }


def _extract_public_runtime_signals(row):
    """Extract solver-visible runtime status without exposing host paths or private metadata."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    raw_exit = meta.get("exit_code")
    exit_code = raw_exit if type(raw_exit) is int else None
    raw_wall = row.get("wall_time_sec")
    wall_time_sec = (
        round(float(raw_wall), 1)
        if isinstance(raw_wall, (int, float))
        and not isinstance(raw_wall, bool)
        and math.isfinite(raw_wall)
        else None
    )
    predicted = row.get("predicted") if isinstance(row.get("predicted"), str) else ""
    empty_patch = not predicted.strip()
    timed_out = exit_code == 124
    return {
        "wall_time_sec": wall_time_sec,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "empty_patch": empty_patch,
    }


def _project_full_trajectory(value, *, max_messages: int, max_value_chars: int):
    if not isinstance(value, list):
        raise ValueError("Training feedback requires a Diana message list")
    selected = value
    omitted_middle = 0
    if len(value) > max_messages:
        head_count = max(1, max_messages // 4)
        tail_count = max_messages - head_count
        omitted_middle = len(value) - max_messages
        selected = [*value[:head_count], *(value[-tail_count:] if tail_count else [])]
    projected = []
    for index, item in enumerate(selected):
        if omitted_middle and index == max(1, max_messages // 4):
            projected.append({"omitted_middle_items": omitted_middle})
        if not isinstance(item, dict):
            raise ValueError("Training feedback requires Diana message objects")
        entry = {
            key: _clip_text(_public_value(key, item_value), max_value_chars)
            for key in _TRAJECTORY_FIELDS
            if (item_value := item.get(key)) is not None
        }
        if isinstance(item.get("is_error"), bool):
            entry["is_error"] = item["is_error"]
        projected.append(entry)
    if omitted_middle and tail_count == 0:
        projected.append({"omitted_middle_items": omitted_middle})
    return projected


class CausalTraceFeedback(TrainingFeedback):
    """Opt-in training-only projection preserving multi-step trajectories and runtime signals.

    Unlike the narrow default TrainingFeedback (2 trajectory items), this projector keeps the
    opening and terminal steps of failed training executions plus solver runtime status
    (timeout/empty-patch/wall-time) so causal diagnosis and Self-Harness proposers can observe
    late tool failures. Ground truth, credentials, host paths, and private scorer metadata
    remain strictly excluded.
    """

    def __init__(
        self,
        collector,
        executor,
        *,
        max_trajectory_messages: int = 80,
        max_message_chars: int = 1800,
        max_problem_chars: int = 2400,
        max_prediction_chars: int = 1600,
        as_batch_item: bool = False,
    ):
        super().__init__(collector, executor)
        for name, val in (
            ("max_trajectory_messages", max_trajectory_messages),
            ("max_message_chars", max_message_chars),
            ("max_problem_chars", max_problem_chars),
            ("max_prediction_chars", max_prediction_chars),
        ):
            if type(val) is not int or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(as_batch_item) is not bool:
            raise TypeError("as_batch_item must be a boolean")
        self.max_trajectory_messages = max_trajectory_messages
        self.max_message_chars = max_message_chars
        self.max_problem_chars = max_problem_chars
        self.max_prediction_chars = max_prediction_chars
        self.as_batch_item = as_batch_item

    @property
    def identity(self):
        return {
            "schema": "alphahebe.causal-trace-feedback.v1",
            "as_batch_item": self.as_batch_item,
            "authority": "search",
            "max_trajectory_messages": self.max_trajectory_messages,
            "max_message_chars": self.max_message_chars,
            "max_problem_chars": self.max_problem_chars,
            "max_prediction_chars": self.max_prediction_chars,
            "ground_truth": "excluded",
            "private_scorer_metadata": "excluded",
        }

    def __call__(self, feedback):
        result = self._result(feedback)
        records = result["records"]
        if self.as_batch_item:
            if len(records) != 1:
                raise ValueError("as_batch_item requires a single-task training execution")
            return self._project_record(records[0], include_batch_identity=False)
        tasks = defaultdict(list)
        traces = []
        for row in records:
            tasks[row["task_id"]].append(float(row["score"]))
            traces.append(self._project_record(row, include_batch_identity=True))
        return {
            "per_task": {task: sum(scores) / len(scores) for task, scores in tasks.items()},
            "traces": traces,
        }

    def _project_record(self, row, *, include_batch_identity: bool):
        score = float(row["score"])
        runtime = _extract_public_runtime_signals(row)
        projected = {
            "status": "passed" if score == 1.0 else "failed",
            "sample_index": row.get("sample_index", 0),
            **runtime,
        }
        if include_batch_identity:
            projected["task_id"] = row.get("task_id")
            projected["score"] = score
        if score < 1.0:
            projected["problem"] = _clip_text(row.get("problem"), self.max_problem_chars)
            projected["predicted"] = _clip_text(row.get("predicted"), self.max_prediction_chars)
            projected["trajectory"] = _project_full_trajectory(
                row.get("trajectory"),
                max_messages=self.max_trajectory_messages,
                max_value_chars=self.max_message_chars,
            )
            score_meta = row.get("score_metadata")
            if isinstance(score_meta, dict) and isinstance(score_meta.get("candidate_error"), str):
                projected["candidate_error"] = _clip_text(
                    score_meta["candidate_error"], self.max_message_chars
                )
        return projected

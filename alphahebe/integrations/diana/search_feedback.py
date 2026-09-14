"""Explicit training-only projection of Diana's private result records."""

import json
import re
from collections import defaultdict


class TrainingFeedback:
    def __init__(self, collector, executor):
        if collector.authority != "search":
            raise ValueError("Only search executions may supply optimizer feedback")
        self.collector, self.executor = collector, executor

    def __call__(self, feedback):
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
        tasks = defaultdict(list)
        traces = []
        for row in result["records"]:
            tasks[row["task_id"]].append(float(row["score"]))
            # Never project ground_truth, scorer rationale/metadata, request
            # configuration, credentials, host paths or arbitrary result metadata.
            traces.append(
                {
                    key: row.get(key)
                    for key in (
                        "task_id",
                        "sample_index",
                        "problem",
                        "predicted",
                        "score",
                        "trajectory",
                    )
                }
            )
        return {
            "per_task": {task: sum(scores) / len(scores) for task, scores in tasks.items()},
            "traces": traces,
        }

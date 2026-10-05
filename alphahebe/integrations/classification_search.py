"""Repeated classification measurements with public execution/private feedback.

Composition owns label extraction, dataset authorization and durable execution
logs. A failed execution aborts a measurement: it is never a zero or a success.
Use a separate evaluator for final validation, after freezing the candidate.
"""

from __future__ import annotations

import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from alphahebe._internal.json_file import digest
from alphahebe.evidence import SearchTrialFeedback


def compact_classification_feedback(measured, *, retain_call_inputs=False):
    """Keep complete decision evidence without duplicating rendered transports.

    The execution log remains the authoritative record of exact messages and
    service traces. Reflection receives the public input, human-authorized
    guidance, predictions and model results. Repeated copies of rendered
    messages and service request payloads are replaced by their responses;
    callers should bind this projection with an explicit identity.
    """

    if type(retain_call_inputs) is not bool:
        raise ValueError("retain_call_inputs must be a boolean")
    diagnostics = copy.deepcopy(dict(measured.diagnostics))
    examples = []
    for example in diagnostics.get("examples", []):
        predictions = [row["prediction"] for row in example["executions"]]
        results = [copy.deepcopy(row["evidence"]["result"]) for row in example["executions"]]
        summary = {
            "task_id": example["task_id"],
            "target": example["target"],
            "training_guidance": copy.deepcopy(example["training_guidance"]),
            "agreement": example["agreement"],
            "predictions": predictions,
            "results": results,
        }
        executions = []
        for row in example["executions"]:
            calls = []
            for call in row["evidence"]["calls"]:
                compact = {"service": call["service"], "status": call["status"]}
                if retain_call_inputs:
                    supplied = {
                        key: copy.deepcopy(call[key])
                        for key in ("messages", "request", "input", "payload")
                        if key in call
                    }
                    if supplied:
                        compact["request"] = supplied
                for source, destination in (
                    ("result", "response"),
                    ("raw_output", "raw_output"),
                    ("text", "response_text"),
                ):
                    if source in call:
                        compact[destination] = copy.deepcopy(call[source])
                calls.append(compact)
            executions.append(
                {
                    "prediction": row["prediction"],
                    "evidence": {
                        "calls": calls,
                        "result": copy.deepcopy(row["evidence"]["result"]),
                    },
                }
            )
        examples.append(
            {
                "task_id": example["task_id"],
                "summary": summary,
                "public_input": copy.deepcopy(example["public_input"]),
                "target": example["target"],
                "training_guidance": copy.deepcopy(example["training_guidance"]),
                "agreement": example["agreement"],
                "executions": executions,
            }
        )
    if "examples" in diagnostics:
        diagnostics["examples"] = examples
    return diagnostics


@dataclass(frozen=True)
class LabeledExample:
    task_id: str
    public_input: Any
    label: str
    training_guidance: dict = field(default_factory=dict)


class RepeatedClassificationTrials:
    """Run every occurrence/repeat afresh; average outcomes, never cherry-pick.

    ``execute(candidate, public_input, execution_id=..., timeout_s=...)`` returns
    ``{"prediction": <class string>, "evidence": <JSON data>}``. The callback
    must enforce transport deadlines and raise on parsing/execution failures.
    It receives no label or human rationale. Batches may repeat task IDs.
    """

    def __init__(self, examples, *, classes, execute, candidate_digest, repeats=3, workers=2):
        if type(repeats) is not int or repeats < 1 or type(workers) is not int or workers < 1:
            raise ValueError("repeats and workers must be positive integers")
        if not classes or any(not isinstance(c, str) or not c for c in classes):
            raise ValueError("classes must be nonempty strings")
        if len(set(classes)) != len(classes):
            raise ValueError("classes must be unique")
        self.classes = tuple(classes)
        self.examples = {}
        for row in examples:
            if not isinstance(row, LabeledExample) or not row.task_id or row.label not in classes:
                raise ValueError("Invalid labeled example")
            if row.task_id in self.examples:
                raise ValueError("Duplicate task ID")
            self.examples[row.task_id] = copy.deepcopy(row)
        counts = Counter(row.label for row in self.examples.values())
        if set(counts) != set(classes):
            raise ValueError("Full population must contain every declared class")
        self.weights = {
            label: len(self.examples) / (len(classes) * count) for label, count in counts.items()
        }
        self.execute, self.candidate_digest = execute, candidate_digest
        self.repeats, self.workers = repeats, workers
        self.trials_used = 0
        self.reports = []

    def measure(self, candidate, task_ids, *, execution_id, timeout_s):
        ids = tuple(task_ids)
        if not ids or any(task not in self.examples for task in ids):
            raise ValueError("Unknown or empty evaluation batch")
        jobs = [(i, task, repeat) for i, task in enumerate(ids) for repeat in range(self.repeats)]
        artifact_digest = self.candidate_digest(candidate)

        def run(job):
            occurrence, task, repeat = job
            # Deep copies prevent one callback from mutating another trial's inputs.
            result = self.execute(
                copy.deepcopy(candidate),
                copy.deepcopy(self.examples[task].public_input),
                execution_id=f"{execution_id}/occurrence-{occurrence}/repeat-{repeat}",
                timeout_s=timeout_s,
            )
            if not isinstance(result, dict) or result.get("prediction") not in self.classes:
                raise ValueError("Execution returned no valid class prediction")
            if (
                "evidence" not in result
                or result.get("error")
                or result.get("status", "complete") != "complete"
            ):
                raise ValueError("Execution failed or omitted evidence")
            digest(result)
            return copy.deepcopy(result)

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            outcomes = list(pool.map(run, jobs))
        if self.candidate_digest(candidate) != artifact_digest:
            raise ValueError("Candidate changed during measurement")
        examples, weighted = [], []
        correct_by_class = Counter()
        total_by_class = Counter()
        predicted = Counter()
        for index, task in enumerate(ids):
            sample = self.examples[task]
            rows = outcomes[index * self.repeats : (index + 1) * self.repeats]
            hits = sum(row["prediction"] == sample.label for row in rows)
            correct_by_class[sample.label] += hits
            total_by_class[sample.label] += self.repeats
            predicted.update(row["prediction"] for row in rows)
            weighted.append(hits / self.repeats * self.weights[sample.label])
            examples.append(
                {
                    "task_id": task,
                    "public_input": copy.deepcopy(sample.public_input),
                    "target": sample.label,
                    "training_guidance": copy.deepcopy(sample.training_guidance),
                    "executions": rows,
                    "agreement": hits / self.repeats,
                }
            )
        recalls = {
            label: correct_by_class[label] / total_by_class[label]
            if total_by_class[label]
            else None
            for label in self.classes
        }
        metrics = {
            "accuracy": sum(correct_by_class.values()) / len(outcomes),
            "balanced_accuracy": (
                sum(recalls.values()) / len(self.classes)
                if all(v is not None for v in recalls.values())
                else None
            ),
            "class_recall": recalls,
            "predicted_distribution": dict(predicted),
            "executions": len(outcomes),
            "occurrences": len(ids),
            "repeats": self.repeats,
        }
        return {
            "artifact_digest": artifact_digest,
            "metrics": metrics,
            "examples": examples,
            "scores": weighted,
        }

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        if batch.split not in {"train", "selection"}:
            raise ValueError("Validation is not an optimization batch")
        self.trials_used += 1
        report = self.measure(
            candidate, batch.example_ids, execution_id=candidate_id, timeout_s=timeout_s
        )
        self.reports.append({"candidate_id": candidate_id, "split": batch.split, **report})
        diagnostics = {
            "batch": {"split": batch.split, "example_ids": batch.example_ids},
            "scores": report["scores"],
            "evidence_ids": [
                f"{candidate_id}/occurrence-{i}" for i in range(len(batch.example_ids))
            ],
        }
        if batch.split == "train":
            diagnostics["examples"] = report["examples"]
        return SearchTrialFeedback(
            candidate_id,
            report["artifact_digest"],
            sum(report["scores"]) / len(report["scores"]),
            diagnostics=diagnostics,
        )

    def measure_frozen(
        self, candidate, task_ids, *, cache, execution_id, timeout_s, independent=False
    ):
        """Final-only reuse; run()/measure() deliberately remain fresh training measurements."""
        ids = tuple(task_ids)
        if not ids or any(task not in self.examples for task in ids):
            raise ValueError("Unknown or empty evaluation batch")
        artifact = self.candidate_digest(candidate)
        result = cache.evaluate(
            artifact_digest=artifact,
            dataset_identity={
                "examples": [self.examples[task].__dict__ for task in ids],
                "classes": self.classes,
                "weights": self.weights,
            },
            sampling_identity={
                "repeats": self.repeats,
                "workers": self.workers,
                "timeout_s": timeout_s,
            },
            execution_id=execution_id,
            independent=independent,
            execute=lambda: {
                "status": "complete",
                "measurement": self.measure(
                    candidate, ids, execution_id=execution_id, timeout_s=timeout_s
                ),
            },
        )
        if self.candidate_digest(candidate) != artifact:
            raise ValueError("Candidate changed during frozen evaluation")
        return result

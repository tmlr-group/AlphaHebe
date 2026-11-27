"""Repeated classification measurements with public execution/private feedback.

Composition owns label extraction, dataset authorization and durable execution
logs. A failed execution aborts a measurement: it is never a zero or a success.
Use a separate evaluator for final validation, after freezing the candidate.
"""

from __future__ import annotations

import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.runs.search_journal import SearchJournal


def _compact_execution_evidence(evidence, *, retain_call_inputs):
    if not isinstance(evidence, dict) or not {"calls", "result"} & evidence.keys():
        # Keep the outer evidence a mapping for diagnosis consumers without
        # claiming that arbitrary JSON contains model results or service calls.
        return {"observation": copy.deepcopy(evidence)}
    remaining = dict(evidence)
    projected = {}
    if "result" in remaining:
        projected["result"] = copy.deepcopy(remaining.pop("result"))
    if isinstance(remaining.get("calls"), list):
        calls = []
        for call in remaining.pop("calls"):
            if not isinstance(call, dict):
                calls.append({"observation": copy.deepcopy(call)})
                continue
            compact = {
                key: copy.deepcopy(call[key]) for key in ("service", "status") if key in call
            }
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
            other = {
                key: copy.deepcopy(value)
                for key, value in call.items()
                if key
                not in {
                    "service",
                    "status",
                    "messages",
                    "request",
                    "input",
                    "payload",
                    "result",
                    "raw_output",
                    "text",
                }
            }
            if other:
                compact["observation"] = other
            calls.append(compact)
        projected["calls"] = calls
    if remaining or not projected:
        projected["observation"] = copy.deepcopy(remaining)
    return projected


def compact_classification_feedback(measured, *, retain_call_inputs=False):
    """Keep complete decision evidence without duplicating rendered transports.

    The execution log remains the authoritative record of exact messages and
    service traces. Reflection receives the public input, human-authorized
    guidance, predictions and model results. Repeated copies of rendered
    messages and service request payloads are replaced by their responses;
    callers should bind this projection with an explicit identity. Generic JSON
    is retained under ``evidence.observation``. Missing ``calls`` or ``result``
    fields stay absent; summary results are included only for complete coverage
    of the repeats, without substituting null for a missing observation.
    """

    if type(retain_call_inputs) is not bool:
        raise ValueError("retain_call_inputs must be a boolean")
    diagnostics = copy.deepcopy(dict(measured.diagnostics))
    examples = []
    for example in diagnostics.get("examples", []):
        predictions = [row["prediction"] for row in example["executions"]]
        summary = {
            "task_id": example["task_id"],
            "target": example["target"],
            "training_guidance": copy.deepcopy(example["training_guidance"]),
            "agreement": example["agreement"],
            "predictions": predictions,
        }
        executions = [
            {
                "prediction": row["prediction"],
                "evidence": _compact_execution_evidence(
                    row["evidence"], retain_call_inputs=retain_call_inputs
                ),
            }
            for row in example["executions"]
        ]
        if all("result" in row["evidence"] for row in executions):
            summary["results"] = [copy.deepcopy(row["evidence"]["result"]) for row in executions]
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
    Opt-in receipt storage binds an explicit executor/runtime identity and enables
    recovery without invoking the executor. The caller holds the exclusive run
    lock; receipts are private and must not enter the target workspace.
    """

    def __init__(
        self,
        examples,
        *,
        classes,
        execute,
        candidate_digest,
        repeats=3,
        workers=2,
        receipt_directory=None,
        execution_identity=None,
    ):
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
        if (receipt_directory is None) != (execution_identity is None):
            raise ValueError("receipt_directory and execution_identity must be supplied together")
        if execution_identity is not None and (
            not isinstance(execution_identity, dict) or not execution_identity
        ):
            raise ValueError("execution_identity must be a nonempty explicit runtime identity")
        self.receipt_directory = Path(receipt_directory) if receipt_directory is not None else None
        self.receipt_identity = {
            "protocol": "alphahebe.classification-trials.v1",
            "execution": copy.deepcopy(execution_identity),
            "population": [row.__dict__ for row in self.examples.values()],
            "classes": self.classes,
            "repeats": repeats,
            "workers": workers,
        }
        if self.receipt_directory is not None:
            digest(self.receipt_identity)
        self._consumed_receipts = set()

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
        return self._report(artifact_digest, ids, outcomes)

    def _report(self, artifact_digest, ids, outcomes):
        """Score complete observations identically during execution and recovery."""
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
        request = (
            self._request(candidate, candidate_id, parent_id, timeout_s, batch)
            if self.receipt_directory is not None
            else None
        )
        journal = self._receipt_journal(request, resume=False) if request is not None else None
        self.trials_used += 1

        def measure():
            report = self.measure(
                candidate, batch.example_ids, execution_id=candidate_id, timeout_s=timeout_s
            )
            return {
                "report": report,
                "feedback": asdict(self._feedback(candidate_id, batch, report)),
            }

        result = journal.call(request, measure) if journal is not None else measure()
        if journal is not None:
            journal.finish()
        report = result["report"]
        self.reports.append({"candidate_id": candidate_id, "split": batch.split, **report})
        if request is not None:
            self._consumed_receipts.add(digest(request))
        return self._feedback(candidate_id, batch, report)

    def _feedback(self, candidate_id, batch, report):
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

    def _request(self, candidate, candidate_id, parent_id, timeout_s, batch):
        if batch.split not in {"train", "selection"}:
            raise ValueError("Validation is not an optimization batch")
        return {
            "artifact_digest": self.candidate_digest(candidate),
            "candidate_id": candidate_id,
            "parent_id": parent_id,
            "timeout_s": timeout_s,
            "batch": asdict(batch),
        }

    def _receipt_journal(self, request, *, resume):
        if self.receipt_directory is None:
            return None
        path = self.receipt_directory / (digest(request) + ".json")
        if resume and not path.exists():
            return None
        return SearchJournal(path, self.receipt_identity, resume=resume)

    def _completed_receipt(self, candidate, candidate_id, parent_id, timeout_s, batch):
        request = self._request(candidate, candidate_id, parent_id, timeout_s, batch)
        journal = self._receipt_journal(request, resume=True)
        if journal is None:
            return None
        if digest(journal.state["identity"]) != digest(self.receipt_identity):
            raise ValueError("Classification receipt runtime identity mismatch")
        calls = journal.state["calls"]
        if len(calls) != 1 or digest(calls[0]["request"]) != digest(request):
            raise ValueError("Classification receipt request mismatch")
        if calls[0]["status"] != "complete":
            return None
        raw = calls[0]["result"]
        report = raw["report"]
        ids = tuple(batch.example_ids)
        if len(report["examples"]) != len(ids):
            raise ValueError("Classification receipt batch mismatch")
        outcomes = []
        for task, row in zip(ids, report["examples"], strict=True):
            expected = self.examples[task]
            if (
                row["task_id"] != task
                or row["target"] != expected.label
                or digest(row["public_input"]) != digest(expected.public_input)
                or digest(row["training_guidance"]) != digest(expected.training_guidance)
                or len(row["executions"]) != self.repeats
            ):
                raise ValueError("Classification receipt example identity mismatch")
            for outcome in row["executions"]:
                if (
                    not isinstance(outcome, dict)
                    or outcome.get("prediction") not in self.classes
                    or "evidence" not in outcome
                    or outcome.get("error")
                    or outcome.get("status", "complete") != "complete"
                ):
                    raise ValueError("Classification receipt contains incomplete execution")
                outcomes.append(outcome)
        rebuilt = self._report(request["artifact_digest"], ids, outcomes)
        feedback = self._feedback(candidate_id, batch, rebuilt)
        if digest(report) != digest(rebuilt) or digest(raw["feedback"]) != digest(asdict(feedback)):
            raise ValueError("Classification receipt score differs from complete observations")
        return request, rebuilt, feedback

    def reconcile_trial(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        """Inspect the owner's completed measurement; never call the executor."""
        saved = self._completed_receipt(candidate, candidate_id, parent_id, timeout_s, batch)
        return saved[2] if saved is not None else None

    def restore_trial(self, candidate, *, feedback, candidate_id, parent_id, timeout_s, batch):
        """Restore counters and reports only from matching complete owner receipts."""
        saved = self._completed_receipt(candidate, candidate_id, parent_id, timeout_s, batch)
        if saved is None:
            raise RuntimeError("Classification recovery requires a complete owner receipt")
        request, report, restored = saved
        key = digest(request)
        if key in self._consumed_receipts:
            raise ValueError("Classification measurement already restored")
        if digest(asdict(feedback)) != digest(asdict(restored)):
            raise ValueError("Classification feedback differs from its owner receipt")
        self.trials_used += 1
        self.reports.append(
            {"candidate_id": candidate_id, "split": batch.split, **copy.deepcopy(report)}
        )
        self._consumed_receipts.add(key)
        return restored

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

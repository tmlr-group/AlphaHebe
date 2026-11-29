"""Numeric task composition, including one-instance objectives and raw metrics."""

from __future__ import annotations

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.workflows.fixed.task import (
    WorkflowTask,
    call_factory,
    check_target_identity,
    factory_identity,
    require_keys,
)


class NumericTrials:
    """Fresh complete execution for each requested occurrence and repeat."""

    def __init__(self, rows, *, execute, adapter, repeats, workers, receipts, identity):
        self.rows = {}
        for row in rows:
            require_keys(row, {"task_id", "public_input", "training_guidance"}, "numeric task")
            task = row["task_id"]
            if not isinstance(task, str) or not task or task in self.rows:
                raise ValueError("Numeric task IDs must be nonempty and unique")
            self.rows[task] = copy.deepcopy(row)
        if not self.rows:
            raise ValueError("Numeric tasks must be nonempty")
        self.execute, self.adapter = execute, adapter
        self.repeats, self.workers = repeats, workers
        self.receipts, self.identity = Path(receipts), identity
        self.trials_used = 0
        self._consumed = set()

    def _request(self, candidate, candidate_id, parent_id, timeout_s, batch):
        if batch.split not in {"train", "selection"} or any(
            task not in self.rows for task in batch.example_ids
        ):
            raise ValueError("Numeric search requires an authorized nonempty task batch")
        return {
            "artifact_digest": self.adapter.candidate_digest(candidate),
            "candidate_id": candidate_id,
            "parent_id": parent_id,
            "timeout_s": timeout_s,
            "batch": asdict(batch),
        }

    def _feedback(self, request, outcomes):
        ids = request["batch"]["example_ids"]
        if len(outcomes) != len(ids) * self.repeats:
            raise ValueError("Numeric measurement has incomplete repeats")
        scores, examples = [], []
        for index, task in enumerate(ids):
            rows = outcomes[index * self.repeats : (index + 1) * self.repeats]
            for result in rows:
                if (
                    not isinstance(result, dict)
                    or result.get("status", "complete") != "complete"
                    or result.get("error")
                    or "evidence" not in result
                    or type(result.get("score")) not in (int, float)
                    or not math.isfinite(result["score"])
                ):
                    raise ValueError("Numeric execution failed or lacks a finite score/evidence")
                digest(result)
            score = sum(row["score"] for row in rows) / self.repeats
            scores.append(score)
            sample = self.rows[task]
            examples.append(
                {
                    "task_id": task,
                    "public_input": copy.deepcopy(sample["public_input"]),
                    "training_guidance": copy.deepcopy(sample.get("training_guidance", {})),
                    "score": score,
                    "executions": copy.deepcopy(rows),
                }
            )
        diagnostics = {
            "batch": request["batch"],
            "scores": scores,
            "evidence_ids": [f"{request['candidate_id']}/occurrence-{i}" for i in range(len(ids))],
        }
        if request["batch"]["split"] == "train":
            diagnostics["examples"] = examples
        return SearchTrialFeedback(
            request["candidate_id"],
            request["artifact_digest"],
            sum(scores) / len(scores),
            diagnostics=diagnostics,
        )

    def run(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        request = self._request(candidate, candidate_id, parent_id, timeout_s, batch)
        journal = SearchJournal(self.receipts / (digest(request) + ".json"), self.identity)
        self.trials_used += 1

        def measure():
            jobs = [
                (i, task, repeat)
                for i, task in enumerate(batch.example_ids)
                for repeat in range(self.repeats)
            ]

            def execute(job):
                index, task, repeat = job
                return self.execute(
                    copy.deepcopy(candidate),
                    copy.deepcopy(self.rows[task]["public_input"]),
                    execution_id=f"{candidate_id}/occurrence-{index}/repeat-{repeat}",
                    timeout_s=timeout_s,
                )

            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                outcomes = list(pool.map(execute, jobs))
            if self.adapter.candidate_digest(candidate) != request["artifact_digest"]:
                raise ValueError("Candidate changed during numeric measurement")
            return {"outcomes": outcomes, "feedback": asdict(self._feedback(request, outcomes))}

        result = journal.call(request, measure)
        journal.finish()
        self._consumed.add(digest(request))
        return self._feedback(request, result["outcomes"])

    def reconcile_trial(self, candidate, *, candidate_id, parent_id, timeout_s, batch):
        request = self._request(candidate, candidate_id, parent_id, timeout_s, batch)
        path = self.receipts / (digest(request) + ".json")
        if not path.exists():
            return None
        journal = SearchJournal(path, self.identity, resume=True)
        calls = journal.state["calls"]
        if len(calls) != 1 or digest(calls[0]["request"]) != digest(request):
            raise ValueError("Numeric receipt request differs")
        if calls[0]["status"] != "complete":
            return None
        record = calls[0]["result"]
        restored = self._feedback(request, record["outcomes"])
        if digest(record["feedback"]) != digest(asdict(restored)):
            raise ValueError("Numeric receipt feedback differs from complete executions")
        return restored

    def restore_trial(self, candidate, *, feedback, **request):
        restored = self.reconcile_trial(candidate, **request)
        if restored is None:
            raise RuntimeError("Numeric recovery requires a completed execution receipt")
        if digest(asdict(restored)) != digest(asdict(feedback)):
            raise ValueError("Recovered numeric feedback differs")
        key = digest(self._request(candidate, **request))
        if key in self._consumed:
            raise ValueError("Numeric receipt already consumed")
        self._consumed.add(key)
        self.trials_used += 1
        return restored


def create_workflow_task(config, context):
    task, candidate, execution = (
        config.task["options"],
        config.candidate["options"],
        config.execution,
    )
    require_keys(task, {"dataset", "selection_ids"}, "workflow task")
    require_keys(candidate, {"factory"}, "workflow candidate")
    require_keys(
        execution["options"], {"executor", "identity", "model_identity"}, "workflow execution"
    )
    context = {**context, "base_dir": config.base_dir, "model": config.models.get("target")}
    supplied = call_factory(candidate["factory"], context)
    if not isinstance(supplied, dict):
        raise TypeError("Workflow candidate factory returns an explicit mapping")
    require_keys(
        supplied,
        {
            "incumbent",
            "artifact_adapter",
            "read_only_context",
            "component_map",
            "candidate_kind",
            "edit_policy",
        },
        "workflow candidate factory result",
    )
    if supplied.get("candidate_kind") != config.candidate["kind"]:
        raise ValueError(
            "Workflow candidate factory does not support the configured candidate kind"
        )
    context.update(supplied)
    binding = execution["options"]["executor"]
    execute = call_factory(binding, context)
    if not callable(execute):
        raise TypeError("Executor factory must return a callable")
    context["executor"] = execute
    effective = (
        call_factory(execution["options"]["model_identity"], context)
        if "model_identity" in execution["options"]
        else getattr(execute, "model_identity", None)
    )
    check_target_identity(config.models.get("target"), effective)
    dataset = task["dataset"]
    rows = call_factory(dataset, context)
    identity = {
        "schema": "alphahebe.numeric-task.v1",
        "candidate": factory_identity(candidate["factory"], base_dir=config.base_dir),
        "dataset_factory": factory_identity(dataset, base_dir=config.base_dir),
        "executor": factory_identity(binding, base_dir=config.base_dir),
        "dataset": rows,
        "target_model": effective,
        "runtime": call_factory(execution["options"]["identity"], context)
        if "identity" in execution["options"]
        else {},
        "repeats": execution["repeats"],
        "workers": execution["workers"],
    }
    for name in ("identity", "model_identity"):
        if name in execution["options"]:
            identity[name + "_factory"] = factory_identity(
                execution["options"][name], base_dir=config.base_dir
            )
    selection_ids = tuple(task.get("selection_ids", [row["task_id"] for row in rows]))
    if not selection_ids or any(
        not isinstance(task_id, str) or task_id not in {row["task_id"] for row in rows}
        for task_id in selection_ids
    ):
        raise ValueError("Numeric selection_ids must reference authorized numeric tasks")
    digest(identity)
    trials = NumericTrials(
        rows,
        execute=execute,
        adapter=supplied["artifact_adapter"],
        repeats=execution["repeats"],
        workers=execution["workers"],
        receipts=context["execution_dir"] / "receipts",
        identity=identity,
    )
    options = config.acceptance["options"]
    require_keys(options, {"promotion"}, "workflow acceptance")
    promotion = None
    if config.acceptance["promotion"] == "independent":
        if "promotion" not in options:
            raise ValueError("Independent acceptance requires a promotion binding")
        identity["promotion"] = factory_identity(options["promotion"], base_dir=config.base_dir)

        def promotion(result):
            return call_factory(
                options["promotion"],
                {**context, "result": result, "scoring": config.search["scoring"]},
            )
    elif options:
        raise ValueError("Disabled acceptance cannot configure a promotion binding")
    return WorkflowTask(
        supplied["incumbent"],
        supplied["artifact_adapter"],
        trials,
        tuple(trials.rows),
        read_only_context=supplied.get("read_only_context", {}),
        component_map=supplied.get("component_map"),
        edit_policy=supplied.get("edit_policy"),
        promotion=promotion,
        identity=identity,
        selection_ids=tuple(task["selection_ids"]) if "selection_ids" in task else None,
        candidate_kind=supplied["candidate_kind"],
    )

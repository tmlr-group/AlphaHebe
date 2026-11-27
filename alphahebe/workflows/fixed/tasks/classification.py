"""Configured source classification with public execution/private feedback."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path

from alphahebe._internal.json_file import digest
from alphahebe.integrations.bindings.classification_search import (
    LabeledExample,
    RepeatedClassificationTrials,
    compact_classification_feedback,
)
from alphahebe.workflows.fixed.task import (
    WorkflowTask,
    call_factory,
    check_target_identity,
    factory_identity,
)


def _path(value, path):
    """Follow a declared JSON field path without guessing a task's schema."""
    if isinstance(path, str):
        path = path.split(".")
    if not isinstance(path, list | tuple) or not path:
        raise ValueError("Field paths must be nonempty strings or lists")
    for key in path:
        if isinstance(value, Mapping) and isinstance(key, str):
            value = value[key]
        elif isinstance(value, list | tuple) and type(key) is int:
            value = value[key]
        else:
            raise ValueError(f"Cannot read configured field path {path!r}")
    return value


def _dataset(spec, context):
    if not isinstance(spec, dict):
        raise ValueError("Classification dataset must be a mapping")
    if "loader" in spec:
        if set(spec) - {"loader", "args", "kwargs", "inject"}:
            raise ValueError("Dataset loader cannot also declare a local data schema")
        return list(
            call_factory(
                {key: item for key, item in spec.items() if key != "loader"}
                | {"factory": spec["loader"]},
                context,
            )
        )
    if set(spec) - {"path", "fields"} or "path" not in spec:
        raise ValueError("Dataset needs a loader or a JSONL path and fields")
    fields = spec.get(
        "fields",
        {
            "task_id": "task_id",
            "public_input": "public_input",
            "label": "label",
        },
    )
    if (
        not isinstance(fields, dict)
        or set(fields)
        - {
            "task_id",
            "public_input",
            "label",
            "training_guidance",
        }
        or {"task_id", "public_input", "label"} - set(fields)
    ):
        raise ValueError("Dataset fields must declare task_id, public_input and label")
    path = Path(spec["path"])
    if not path.is_absolute():
        path = Path(context["base_dir"]) / path
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            guidance = (
                _path(row, fields["training_guidance"]) if "training_guidance" in fields else {}
            )
            examples.append(
                LabeledExample(
                    _path(row, fields["task_id"]),
                    _path(row, fields["public_input"]),
                    _path(row, fields["label"]),
                    guidance,
                )
            )
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid classification row {number} in {path}") from exc
    return examples


def _setup(spec, context):
    if not isinstance(spec, dict):
        raise ValueError("Source setup must be a configured factory")
    value = call_factory({key: item for key, item in spec.items() if key != "returns"}, context)
    fields = spec.get("returns")
    if fields is not None:
        if set(fields) != {"workspace", "incumbent", "baseline"}:
            raise ValueError("Setup returns must name workspace, incumbent and baseline")
        return {
            name: _path(value, path if isinstance(path, str | list | tuple) else [path])
            for name, path in fields.items()
        }
    if isinstance(value, Mapping):
        if {"workspace", "incumbent", "baseline"} - set(value):
            raise ValueError("Setup omitted workspace, incumbent or baseline")
        return {name: value[name] for name in ("workspace", "incumbent", "baseline")}
    if isinstance(value, list | tuple) and len(value) == 3:
        workspace, incumbent, baseline = value
        return {"workspace": workspace, "incumbent": incumbent, "baseline": baseline}
    raise ValueError("Setup must return (workspace, incumbent, baseline) or declare returns")


def _effective_model(spec, execute, context):
    if spec is None:
        value = getattr(execute, "identity", None)
    else:
        if not isinstance(spec, dict):
            raise ValueError("Model identity must declare a factory and optional fields")
        value = call_factory({key: item for key, item in spec.items() if key != "fields"}, context)
        if "fields" in spec:
            if not isinstance(spec["fields"], dict):
                raise ValueError("Model identity fields must be a mapping")
            projected = {}
            for name, path in spec["fields"].items():
                if name.startswith("options."):
                    projected.setdefault("options", {})[name[len("options.") :]] = _path(
                        value, path
                    )
                else:
                    projected[name] = _path(value, path)
            value = projected
    if not isinstance(value, dict) or not value:
        raise ValueError("Target model requires an explicit effective executor model identity")
    digest(value)
    return copy.deepcopy(value)


def create_classification_task(config, context):
    """Bind trusted local source/data/executor factories to repeated trials.

    An identity probe validates an existing frozen executor. It does not pretend
    to change that executor's model. Protected promotion has a separate binding.
    """
    context = {
        **context,
        "base_dir": config.base_dir,
        "models": config.models,
        "target_model": config.models.get("target"),
    }
    task, candidate, execution = (
        config.task.get("options", {}),
        config.candidate.get("options", {}),
        config.execution.get("options", {}),
    )
    unknown = set(task) - {
        "dataset",
        "classes",
        "feedback",
        "feedback_identity",
        "read_only_context",
        "component_map",
        "edit_policy",
    }
    if unknown:
        raise ValueError(f"Unknown classification task options: {sorted(unknown)}")
    if config.candidate.get("kind") != "source":
        raise ValueError("Classification composition requires the source candidate space")
    if set(candidate) - {"setup"} or set(execution) - {"executor", "model_identity", "identity"}:
        raise ValueError(
            "Classification bindings need setup, executor and optional identity bindings"
        )
    if "setup" not in candidate or "executor" not in execution:
        raise ValueError("Classification needs explicit source setup and executor factories")
    acceptance = config.acceptance
    acceptance_options = acceptance["options"]
    if set(acceptance_options) - {"promotion"}:
        raise ValueError("Unknown classification acceptance options")
    promotion_spec = acceptance_options.get("promotion")
    if acceptance["promotion"] == "disabled" and acceptance_options:
        raise ValueError("Disabled acceptance cannot configure a promotion binding")
    if acceptance["promotion"] == "independent" and promotion_spec is None:
        raise ValueError("Independent classification promotion requires a protected binding")
    context.update(_setup(candidate["setup"], context))
    scope, incumbent = context["workspace"], context["incumbent"]
    adapter = scope.adapter()
    context.setdefault("execution_dir", Path(context["output"]) / "executions")
    context.setdefault("resume", False)
    execute = call_factory(execution["executor"], context)
    if not callable(execute):
        raise ValueError("Executor factory must return a callable")
    context["executor"] = execute
    target = config.models.get("target")
    model = None
    if target is not None:
        model = _effective_model(execution.get("model_identity"), execute, context)
        check_target_identity(target, model)
    runtime_identity = (
        call_factory(execution["identity"], context) if "identity" in execution else {}
    )
    if not isinstance(runtime_identity, dict):
        raise ValueError("Execution identity binding must return a mapping")
    bindings = {
        name: factory_identity(spec, base_dir=config.base_dir)
        for name, spec in (("setup", candidate["setup"]), ("executor", execution["executor"]))
    }
    if "loader" in task["dataset"]:
        bindings["dataset"] = factory_identity(task["dataset"]["loader"], base_dir=config.base_dir)
    for name in ("identity", "model_identity"):
        if name in execution:
            bindings[name] = factory_identity(execution[name], base_dir=config.base_dir)
    feedback_spec = task.get("feedback")
    if feedback_spec is not None:
        bindings["feedback"] = factory_identity(feedback_spec, base_dir=config.base_dir)
    if promotion_spec is not None:
        # Fingerprint declared source without importing protected module code.
        bindings["promotion"] = factory_identity(promotion_spec, base_dir=config.base_dir)
    rows = _dataset(task["dataset"], context)
    classes = task.get("classes")
    if not isinstance(classes, list | tuple):
        raise ValueError("Classification classes must be an explicit list")
    identity = {
        "adapter": "alphahebe.classification-task.v1",
        "population": digest([row.__dict__ for row in rows]),
        "source": adapter.candidate_digest(incumbent),
        "target_model": model,
        "bindings": bindings,
        "runtime": runtime_identity,
    }
    trials = RepeatedClassificationTrials(
        rows,
        classes=classes,
        execute=execute,
        candidate_digest=adapter.candidate_digest,
        repeats=config.execution.get("repeats", 1),
        workers=config.execution.get("workers", 1),
        receipt_directory=Path(context["output"]) / "trial-receipts",
        execution_identity=identity,
    )
    if feedback_spec is None:
        feedback, feedback_identity = (
            compact_classification_feedback,
            {"projection": "classification-compact.v2"},
        )
    else:
        feedback = call_factory(feedback_spec, context)
        feedback_identity = task.get("feedback_identity")
        if (
            not callable(feedback)
            or not isinstance(feedback_identity, dict)
            or not feedback_identity
        ):
            raise ValueError("Custom feedback needs a callable and explicit feedback_identity")
    supplied_context = task.get("read_only_context", {})
    if not isinstance(supplied_context, dict):
        raise ValueError("read_only_context must be a mapping")
    promotion = None
    if promotion_spec is not None:
        # The configured function is resolved/called only after search freezes a candidate.
        def promote(result):
            return call_factory(promotion_spec, {**context, "result": result})

        promotion = promote
    return WorkflowTask(
        incumbent=incumbent,
        artifact_adapter=adapter,
        run_trial=trials,
        task_ids=tuple(row.task_id for row in rows),
        feedback=feedback,
        feedback_identity=feedback_identity,
        read_only_context={**scope.context(incumbent), **supplied_context},
        component_map=task.get("component_map"),
        edit_policy=task.get("edit_policy"),
        promotion=promotion,
        identity=identity,
        candidate_kind="source",
    )

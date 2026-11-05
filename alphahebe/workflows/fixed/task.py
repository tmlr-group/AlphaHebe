"""Trusted composition bindings; candidate code never runs in this import path."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from alphahebe._internal.bindings import (
    call_factory as call_factory,
)
from alphahebe._internal.bindings import (
    factory_identity as factory_identity,
)
from alphahebe._internal.bindings import (
    resolve_callable as resolve_callable,
)


@dataclass
class WorkflowTask:
    incumbent: Any
    artifact_adapter: Any
    run_trial: Any
    task_ids: tuple[str, ...]
    feedback: Callable | None = None
    feedback_identity: dict | None = None
    read_only_context: dict = field(default_factory=dict)
    component_map: dict | None = None
    promotion: Callable | None = None
    identity: dict = field(default_factory=dict)
    selection_ids: tuple[str, ...] | None = None
    candidate_kind: str | None = None
    edit_policy: dict | None = None
    # Resolve the final artifact after acceptance without rerunning any effects.
    resolve_selected: Callable | None = None


@dataclass
class ModelTask:
    controller: Any
    checkpoint: Any
    recipes: dict
    search: Any
    feedback: Callable
    feedback_identity: dict
    budget: Any
    identity: dict = field(default_factory=dict)


def require_keys(options: Mapping, allowed: set[str], owner: str) -> None:
    unknown = set(options) - allowed
    if unknown:
        raise ValueError(f"Unknown {owner} options: {sorted(unknown)}")


def check_target_identity(requested: dict | None, effective: Mapping | None) -> None:
    """Refuse a model override that the configured executor cannot prove it uses."""
    if requested is None:
        return
    if not isinstance(effective, Mapping):
        raise ValueError("models.target requires an executor with an effective model identity")
    for key, value in requested.items():
        if key == "options":
            actual = effective.get("options", {})
            if not isinstance(actual, Mapping):
                raise ValueError("Effective target options must be a mapping")
            for option, setting in value.items():
                if actual.get(option) != setting:
                    raise ValueError(f"Executor does not honor models.target.options.{option}")
        elif effective.get(key) != value:
            raise ValueError(f"Executor does not honor models.target.{key}")

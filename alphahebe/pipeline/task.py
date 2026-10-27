"""Trusted composition bindings; candidate code never runs in this import path."""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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


def resolve_callable(reference: str, *, base_dir: Path | None = None) -> Callable:
    if not isinstance(reference, str) or ":" not in reference:
        raise ValueError("A trusted binding must be module:callable or path.py:callable")
    module_name, name = reference.rsplit(":", 1)
    if not name.isidentifier():
        raise ValueError("Binding callable must be an identifier")
    if module_name.endswith(".py"):
        path = Path(module_name)
        if not path.is_absolute():
            path = (base_dir or Path.cwd()) / path
        path = path.resolve(strict=True)
        content = path.read_bytes()
        module_name = "_hebe_binding_" + hashlib.sha256(str(path).encode() + content).hexdigest()
        if module_name in sys.modules:
            module = sys.modules[module_name]
        else:
            spec = importlib.util.spec_from_file_location(module_name, path)
            if spec is None or spec.loader is None:
                raise ValueError("Cannot load trusted binding")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            try:
                exec(compile(content, str(path), "exec"), module.__dict__)
            except BaseException:
                sys.modules.pop(module_name, None)
                raise
    else:
        module = importlib.import_module(module_name)
    value = getattr(module, name)
    if not callable(value):
        raise TypeError("Configured binding is not callable")
    return value


def factory_identity(spec: Mapping | str, *, base_dir: Path | None = None) -> dict:
    """Fingerprint declared binding source without importing a protected callback."""
    reference = spec if isinstance(spec, str) else spec["factory"]
    if not isinstance(reference, str) or ":" not in reference:
        raise ValueError("A trusted binding must be module:callable or path.py:callable")
    module_name, name = reference.rsplit(":", 1)
    if not name.isidentifier():
        raise ValueError("Binding callable must be an identifier")
    if module_name.endswith(".py"):
        source = Path(module_name)
        if not source.is_absolute():
            source = (base_dir or Path.cwd()) / source
    else:
        loaded = sys.modules.get(module_name)
        if loaded is not None:
            source = Path(loaded.__file__)
        else:
            # PathFinder walks package directories without executing __init__.py.
            search_path = None
            module_spec = None
            for index in range(1, len(module_name.split(".")) + 1):
                qualified_name = ".".join(module_name.split(".")[:index])
                module_spec = importlib.machinery.PathFinder.find_spec(qualified_name, search_path)
                if module_spec is None:
                    break
                search_path = module_spec.submodule_search_locations
                if index < len(module_name.split(".")) and search_path is None:
                    module_spec = None
                    break
            if module_spec is None or not module_spec.origin:
                raise ValueError("Trusted binding must have inspectable Python source")
            source = Path(module_spec.origin)
    if source.suffix != ".py":
        raise ValueError("Trusted binding must have inspectable Python source")
    return {"reference": reference, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}


def call_factory(spec: Mapping | str, context: Mapping) -> Any:
    if isinstance(spec, str):
        spec = {"factory": spec}
    if not isinstance(spec, Mapping) or set(spec) - {"factory", "args", "kwargs", "inject"}:
        raise ValueError("Factory accepts factory, args, kwargs and inject only")
    args, kwargs, inject = (
        spec.get("args", []),
        dict(spec.get("kwargs", {})),
        spec.get("inject", {}),
    )
    if not isinstance(args, list) or not isinstance(inject, Mapping):
        raise TypeError("Factory args must be a list and inject a mapping")
    for parameter, token in inject.items():
        if parameter in kwargs:
            raise ValueError("Factory parameter has both a literal and an injected value")
        if token not in context:
            raise ValueError(f"Unknown factory context: {token}")
        kwargs[parameter] = context[token]
    return resolve_callable(spec["factory"], base_dir=context.get("base_dir"))(*args, **kwargs)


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

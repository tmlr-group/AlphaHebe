"""Unified, capability-checked baseline configuration.

The repository historically had one configuration object for the Pi/DeepSeek
baseline arms and separate method-specific entry points.  This module provides
the single public compiler used by ``scripts/run_baseline.py``.  It deliberately
keeps the existing :mod:`alphahebe.workflows.baselines.config` and Diana optimizer as
the execution owners; the compiler only normalizes configuration, validates
capabilities, and records a resolved identity.
"""

from __future__ import annotations

import copy
import json
import math
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from alphahebe._internal.json_file import digest, write_json

UNIFIED_SCHEMA = "alphahebe.baseline-unified.v1"
METHODS = (
    "none",
    "agent_driven",
    "sft",
    "grpo",
    "codapo",
    "dpo",
    "gepa",
    "meta_harness",
    "tthe_frozen",
    "textgrad",
    "skillopt",
    "aflow",
    "ahe",
    "autosaddler",
    "rrsi",
)
OPTIMIZATION_METHODS = frozenset(
    {
        "gepa",
        "meta_harness",
        "tthe_frozen",
        "textgrad",
        "skillopt",
        "aflow",
        "ahe",
        "autosaddler",
        "rrsi",
    }
)
TRAINING_METHODS = frozenset({"sft", "grpo", "codapo", "dpo"})
TARGETS = frozenset(
    {
        "native_code",
        "pi",
        "deepseek_harness",
        "opencode",
        "custom",
        "terminus2",
        "terminus2_native",
        "mini_swe_agent",
    }
)
ARTIFACTS = frozenset({"prompt", "skill", "source", "workflow", "model", "none"})
METHOD_EDIT_SCOPES = {
    "meta_harness": "harness",
    "aflow": "workflow",
    "gepa": "prompt",
    "skillopt": "skill",
    "textgrad": "prompt",
}


class UnifiedSpecificationError(ValueError):
    """Raised before any model, evaluator, container, or trainer side effect."""


class CapabilityBlocked(UnifiedSpecificationError):
    """The requested route is known but its runtime prerequisite is unavailable."""


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """Independent limits owned by one experiment identity."""

    solver_calls: int | None = None
    improver_calls: int | None = None
    diagnostics: int | None = None
    reflection_calls: int | None = None
    critic_calls: int | None = None
    optimizer_calls: int | None = None
    target_measurements: int | None = None
    training_steps: int | None = None
    wall_seconds: float | None = None
    request_tokens: int | None = None
    output_tokens: int | None = None

    def as_dict(self) -> dict[str, int | float | None]:
        return {
            key: getattr(self, key)
            for key in self.__dataclass_fields__
            if getattr(self, key) is not None
        }


@dataclass(frozen=True, slots=True)
class MethodCapability:
    method: str
    target: str
    artifact: str
    backend: str
    status: str
    owner: str
    reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "target": self.target,
            "artifact": self.artifact,
            "backend": self.backend,
            "status": self.status,
            "owner": self.owner,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class UnifiedPlan:
    """Immutable resolved plan handed to a method adapter."""

    method: str
    mode: str
    target: dict[str, Any]
    artifact: dict[str, Any]
    optimizer: dict[str, Any]
    internal_models: dict[str, Any]
    search: dict[str, Any]
    training: dict[str, Any]
    measurement: dict[str, Any]
    resume: dict[str, Any]
    output: dict[str, Any]
    budgets: BudgetSpec
    requested: dict[str, Any]
    base_dir: str = "."
    declared: dict[str, Any] = field(default_factory=dict)
    pipeline: dict[str, Any] = field(default_factory=dict)
    campaign: dict[str, Any] = field(default_factory=dict)
    run_budget: dict[str, Any] = field(default_factory=dict)
    legacy: dict[str, Any] | None = None
    capabilities: tuple[MethodCapability, ...] = field(default_factory=tuple)

    @property
    def resolved(self) -> dict[str, Any]:
        value = {
            "schema": UNIFIED_SCHEMA,
            "method": self.method,
            "mode": self.mode,
            "target": self.target,
            "artifact": self.artifact,
            "optimizer": self.optimizer,
            "internal_models": self.internal_models,
            "search": self.search,
            "training": self.training,
            "measurement": self.measurement,
            "resume": self.resume,
            "output": self.output,
            "budgets": self.budgets.as_dict(),
            "capabilities": [item.as_dict() for item in self.capabilities],
            "pipeline": self.pipeline,
        }
        if self.run_budget:
            value["run_budget"] = self.run_budget
        if self.method in METHOD_EDIT_SCOPES:
            value["edit_scope"] = {
                "kind": METHOD_EDIT_SCOPES[self.method],
                "route": self.artifact.get("edit_route", "vanilla"),
                "profile": self.artifact.get("source", {}).get("edit_scope", "entrypoint")
                if self.method == "meta_harness" and self.artifact["kind"] == "source"
                else self.artifact["kind"],
            }
        if self.campaign:
            value["campaign"] = self.campaign
        if self.legacy is not None:
            value["legacy"] = self.legacy
        return value

    @property
    def identity(self) -> str:
        return digest(self.resolved)


class MethodAdapter(Protocol):
    """Native method adapter contract.

    Adapters receive a resolved plan and a runtime context.  The context must
    supply a real target-harness bridge for prompt methods; it is never replaced
    by a plain LLM question-answering surrogate.
    """

    name: str

    def run(
        self, plan: UnifiedPlan, *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]: ...


def _copy_mapping(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise UnifiedSpecificationError(f"{label} must be a mapping")
    return copy.deepcopy(dict(value))


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnifiedSpecificationError(f"{label} must be a non-empty string")
    return value.strip()


def _positive(value: Any, label: str, *, allow_zero: bool = False) -> int:
    if type(value) is not int or (value < 0 if allow_zero else value < 1):
        bound = "non-negative" if allow_zero else "positive"
        raise UnifiedSpecificationError(f"{label} must be a {bound} integer")
    return value


def _optional_positive(value: Any, label: str, *, float_value: bool = False) -> int | float | None:
    if value is None:
        return None
    if float_value:
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise UnifiedSpecificationError(f"{label} must be positive or null")
        return float(value)
    return _positive(value, label, allow_zero=True)


def _reject_unknown(value: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = set(value) - allowed
    if unknown:
        raise UnifiedSpecificationError(f"unknown {label} keys: {sorted(unknown)}")


def _reject_credentials(value: Any, label: str) -> None:
    """Reject credential values before requested/resolved configs are persisted."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            if label == "target.config" and key == "token_budget_notice":
                if type(nested) is not bool:
                    raise UnifiedSpecificationError(
                        "target.config.token_budget_notice must be boolean"
                    )
                continue
            if key in {"credential_env", "scorer_credential_env"}:
                if not isinstance(nested, Mapping) or any(
                    name not in {"api_key", "token", "password", "authorization", "secret"}
                    or not isinstance(reference, str)
                    or not reference.isidentifier()
                    for name, reference in nested.items()
                ):
                    raise UnifiedSpecificationError(
                        "Credential mappings require environment references"
                    )
                continue
            key_name = str(key).lower()
            looks_like_credential = any(
                token in key_name for token in ("password", "secret", "api_key")
            ) or ("token" in key_name and not key_name.endswith(("tokens", "_budget")))
            if looks_like_credential and not key_name.endswith("_env"):
                raise UnifiedSpecificationError(
                    f"{label}.{key} must be an environment-variable reference, "
                    "not a credential value"
                )
            _reject_credentials(nested, f"{label}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _reject_credentials(nested, f"{label}[{index}]")


def _deep_merge(left: Mapping[str, Any], right: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(left))
    for key, value in right.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _resolve_relative_paths(
    config: Mapping[str, Any], base_dir: str | Path | None
) -> dict[str, Any]:
    if base_dir is None:
        return copy.deepcopy(dict(config))
    root = Path(base_dir).resolve()
    value = copy.deepcopy(dict(config))

    def resolve(mapping: dict[str, Any], key: str) -> None:
        path = mapping.get(key)
        if isinstance(path, str) and path and not Path(path).is_absolute():
            mapping[key] = os.path.abspath(root / Path(path).expanduser())

    for section, keys in (
        (
            "training",
            {
                "preference_data",
                "reference_cache",
                "checkpoint",
                "checkpoint_dir",
                "python",
                "library_path",
            },
        ),
        ("output", {"root"}),
        ("optimizer", {"root"}),
    ):
        mapping = value.get(section)
        if isinstance(mapping, dict):
            for key in keys:
                resolve(mapping, key)
    artifact = value.get("artifact")
    if isinstance(artifact, dict):
        resolve(artifact, "workspace")
        source = artifact.get("source")
        if isinstance(source, dict):
            resolve(source, "workspace")
    target = value.get("target")
    if isinstance(target, dict):
        model = target.get("model")
        if isinstance(model, dict):
            resolve(model, "checkpoint_path")
    benchmark = value.get("measurement")
    if isinstance(benchmark, dict):
        for key in ("benchmark", "search", "promotion"):
            nested = benchmark.get(key)
            if isinstance(nested, dict):
                resolve(nested, "repository_path")
    legacy_harness = value.get("harness")
    if isinstance(legacy_harness, dict):
        source = legacy_harness.get("source")
        if isinstance(source, dict):
            resolve(source, "workspace")
    legacy_model = value.get("model")
    if isinstance(legacy_model, dict):
        resolve(legacy_model, "checkpoint_path")
    legacy_benchmark = value.get("benchmark")
    if isinstance(legacy_benchmark, dict) and isinstance(legacy_benchmark.get("config"), dict):
        resolve(legacy_benchmark["config"], "repository_path")
    training = value.get("training", {})
    reference = training.get("reference_model")
    if isinstance(reference, str) and reference.startswith((".", "~", "/")):
        training["reference_model"] = str((root / Path(reference).expanduser()).resolve())
    measurement = value.get("measurement", {})
    benchmark = measurement.get("benchmark", {})
    if isinstance(benchmark, dict) and isinstance(benchmark.get("config"), dict):
        resolve(benchmark["config"], "repository_path")
    for authority in ("search", "promotion"):
        envelope = measurement.get(authority, {})
        if isinstance(envelope, dict):
            cfg = envelope.get("configuration", {}).get("benchmark_config", {})
            if isinstance(cfg, dict):
                resolve(cfg, "repository_path")
    for section in (value.get("optimizer", {}), value.get("internal_models", {})):
        if not isinstance(section, dict):
            continue
        proposer = section.get("proposer", {})
        if isinstance(proposer, dict):
            resolve(proposer, "auth_file")
            runtime = proposer.get("runtime", {})
            if isinstance(runtime, dict):
                for key in ("sdk_path", "sdk_lock_path", "codex_auth_file"):
                    resolve(runtime, key)
                if "/" in str(runtime.get("node", "")):
                    resolve(runtime, "node")
        diagnosis = section.get("diagnosis", {})
        if isinstance(diagnosis, dict):
            resolve(diagnosis, "taxonomy_path")
    return value


def apply_overrides(
    config: Mapping[str, Any], overrides: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Apply explicit dotted-path CLI overrides after YAML values."""

    result = copy.deepcopy(dict(config))
    for path, value in (overrides or {}).items():
        if not isinstance(path, str) or not path.strip():
            raise UnifiedSpecificationError("CLI override paths must be non-empty strings")
        cursor: dict[str, Any] = result
        parts = path.split(".")
        for part in parts[:-1]:
            if not part or not isinstance(cursor.get(part), Mapping):
                if part not in cursor:
                    cursor[part] = {}
                else:
                    raise UnifiedSpecificationError(f"Cannot override through scalar path {path!r}")
            cursor = cursor[part]
        if not parts[-1]:
            raise UnifiedSpecificationError(f"Invalid CLI override path {path!r}")
        cursor[parts[-1]] = copy.deepcopy(value)
    return result


def _normalize_legacy(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Translate the shipped baseline YAML without changing its authority."""

    algorithm = _copy_mapping(raw.get("algorithm"), "algorithm")
    method = _nonempty(algorithm.get("name"), "algorithm.name")
    harness = _copy_mapping(raw.get("harness"), "harness")
    model = _copy_mapping(raw.get("model"), "model")
    benchmark = _copy_mapping(raw.get("benchmark"), "benchmark")
    proposer = _copy_mapping(raw.get("proposer"), "proposer")
    training = _copy_mapping(raw.get("training"), "training")
    artifact_kind = (
        "source" if method == "meta_harness" else ("workflow" if method == "aflow" else "prompt")
    )
    source = _copy_mapping(harness.get("source"), "harness.source")
    target = {
        "harness": harness.get("name"),
        "runtime": harness.get("config", {}).get("runtime", "diana"),
        "version": harness.get("version"),
        "model": model,
        "endpoint": model.get("api_base") or model.get("api_base_env"),
        "config": _copy_mapping(harness.get("config"), "harness.config"),
    }
    artifact = {
        "kind": artifact_kind,
        "source": source,
        "prompt": target["config"].get("system_prompt"),
        "workflow": target["config"].get("workflow"),
    }
    optimizer = algorithm.get("optimizer", {})
    normalized = {
        "schema": UNIFIED_SCHEMA,
        "method": method,
        "mode": "training"
        if method in TRAINING_METHODS
        else ("optimization" if method in OPTIMIZATION_METHODS else "baseline"),
        "target": target,
        "artifact": artifact,
        "optimizer": optimizer,
        "internal_models": {
            "proposer": proposer,
            "reflection": optimizer.get("reflection", {}),
        },
        "search": {"max_trials": raw.get("max_trials", 4)},
        "training": training,
        "measurement": {
            "benchmark": benchmark,
            "search_samples": benchmark.get("num_samples", 1),
            "promotion_samples": benchmark.get("promotion_num_samples"),
        },
        "resume": {"enabled": False},
        "output": {"run_id": raw.get("run_id")},
        "budgets": {},  # The legacy runner consumes its canonical ComputeBudget unchanged.
    }
    return normalized


def _defaults() -> dict[str, Any]:
    return {
        "schema": UNIFIED_SCHEMA,
        "mode": "baseline",
        "target": {"harness": "pi", "runtime": "diana", "config": {}},
        "artifact": {"kind": "prompt", "constraints": {}, "immutable": []},
        "optimizer": {},
        "internal_models": {},
        "search": {"iterations": 1, "batch_size": 1, "max_trials": 1},
        "training": {},
        "measurement": {"search_samples": 1, "promotion_samples": 1, "repeats": 1},
        "resume": {"enabled": False, "policy": "reject_identity_change"},
        "output": {},
        "budgets": {},
    }


def _validate_budget(raw: Mapping[str, Any]) -> BudgetSpec:
    allowed = set(BudgetSpec.__dataclass_fields__)
    unknown = set(raw) - allowed
    if unknown:
        raise UnifiedSpecificationError(f"Unknown budgets keys: {sorted(unknown)}")
    values: dict[str, int | float | None] = {}
    for name in allowed:
        value = raw.get(name)
        if value is None:
            if name in raw:
                raise UnifiedSpecificationError(f"budgets.{name} cannot disable its native limit")
            values[name] = None
        elif name == "wall_seconds":
            values[name] = _optional_positive(value, f"budgets.{name}", float_value=True)
        else:
            values[name] = _optional_positive(value, f"budgets.{name}")
    return BudgetSpec(**values)


def _capabilities(
    method: str,
    target: Mapping[str, Any],
    artifact: Mapping[str, Any],
    training: Mapping[str, Any],
    engineering: bool = False,
) -> tuple[MethodCapability, ...]:
    target_name = str(target.get("harness") or target.get("runtime") or "custom")
    artifact_kind = str(artifact.get("kind") or "none")
    backend = str(training.get("backend") or target.get("runtime") or "diana")
    status = "experimental"
    reason = None
    if method == "textgrad" and artifact_kind != "prompt":
        status, reason = "unsupported", "the native adapter edits a single text prompt"
    if method == "skillopt" and artifact_kind not in {"skill", "prompt"}:
        status, reason = "unsupported", "SkillOpt requires skill instructions"
    if method == "aflow" and artifact_kind != "workflow":
        status, reason = "unsupported", "AFlow requires a workflow artifact"
    if method == "meta_harness" and artifact_kind != "source" and not engineering:
        status, reason = "unsupported", "Meta-Harness requires a source artifact"
    elif method == "meta_harness" and target_name == "opencode" and not engineering:
        if not str(artifact.get("source", {}).get("entrypoint", "")).endswith(".txt"):
            status, reason = "unsupported", "OpenCode only accepts a text prompt source"
    if method == "dpo" and not training.get("preference_data"):
        status, reason = (
            "blocked",
            "offline DPO requires explicit preference_data and reference identity",
        )
    owner = {
        "none": "alphahebe.optimization.lifecycle",
        "agent_driven": "alphahebe.improver",
        "sft": "alphahebe.optimization.methods.model.sft",
        "grpo": "alphahebe.optimization.methods.model.grpo",
        "codapo": "alphahebe.optimization.methods.model.codapo",
        "dpo": "alphahebe.backends.verl.offline.off_policy",
        "gepa": "alphahebe.optimization.methods.text.gepa",
        "meta_harness": "alphahebe.optimization.methods.text.meta_harness",
        "tthe_frozen": "alphahebe.optimization.methods.text.tthe",
        "textgrad": "alphahebe.optimization.methods.text.textgrad",
        "skillopt": "alphahebe.optimization.methods.text.skillopt",
        "aflow": "alphahebe.optimization.methods.text.aflow",
        "ahe": "alphahebe.integrations.diana.optimization.engineering",
        "autosaddler": "alphahebe.integrations.diana.optimization.engineering",
        "rrsi": "alphahebe.integrations.diana.optimization.engineering",
    }[method]
    return (MethodCapability(method, target_name, artifact_kind, backend, status, owner, reason),)


def compile_config(
    raw: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> UnifiedPlan:
    """Compile legacy or unified YAML into one immutable resolved plan."""

    if not isinstance(raw, Mapping):
        raise UnifiedSpecificationError("configuration must be a mapping")
    source = apply_overrides(raw, overrides)
    expected_schema = (
        "alphahebe.baseline-experiment.v1" if "algorithm" in source else UNIFIED_SCHEMA
    )
    if source.get("schema", expected_schema) != expected_schema:
        raise UnifiedSpecificationError("unsupported configuration schema")
    source = _resolve_relative_paths(source, base_dir)
    allowed_top = {
        "schema",
        "pipeline",
        "campaign",
        "method",
        "mode",
        "target",
        "artifact",
        "optimizer",
        "internal_models",
        "search",
        "training",
        "measurement",
        "resume",
        "output",
        "budgets",
        "run_budget",
        "algorithm",
        "harness",
        "model",
        "benchmark",
        "proposer",
        "max_trials",
        "run_id",
        "acceptance",
    }
    declared = copy.deepcopy(source)
    unknown_top = set(source) - allowed_top
    if unknown_top:
        raise UnifiedSpecificationError(
            f"unknown top-level configuration keys: {sorted(unknown_top)}"
        )
    if "method" in source and "algorithm" in source:
        raise UnifiedSpecificationError("configuration cannot declare both method and algorithm")
    if "method" in source:
        legacy_only = set(source) & {"harness", "model", "benchmark", "proposer"}
        if legacy_only:
            raise UnifiedSpecificationError(
                f"Legacy-only fields in unified schema: {sorted(legacy_only)}"
            )
        source = copy.deepcopy(source)
        if "max_trials" in source:
            search = dict(source.get("search") or {})
            if "max_trials" in search and search["max_trials"] != source["max_trials"]:
                raise UnifiedSpecificationError("max_trials conflicts with search.max_trials")
            search["max_trials"] = source.pop("max_trials")
            source["search"] = search
        if "run_id" in source:
            output = dict(source.get("output") or {})
            if "run_id" in output and output["run_id"] != source["run_id"]:
                raise UnifiedSpecificationError("run_id conflicts with output.run_id")
            output["run_id"] = source.pop("run_id")
            source["output"] = output
    legacy = None
    if "algorithm" in source and "method" not in source:
        legacy = copy.deepcopy(dict(source))
        source = _normalize_legacy(source)
    if legacy is not None:
        from alphahebe.workflows.baselines.config import load_spec

        load_spec(legacy, base_dir=base_dir)
    merged = _deep_merge(_defaults(), source)
    method = _nonempty(merged.get("method"), "method")
    if method not in METHODS:
        raise UnifiedSpecificationError(
            f"unsupported method {method!r}; choose from {list(METHODS)}"
        )
    mode = _nonempty(merged.get("mode"), "mode")
    if mode not in {"baseline", "optimization", "training", "agent"}:
        raise UnifiedSpecificationError("mode must be baseline, optimization, training or agent")

    target = _copy_mapping(merged.get("target"), "target")
    _reject_unknown(
        target,
        {
            "harness",
            "runtime",
            "version",
            "model",
            "endpoint",
            "config",
            "image",
            "image_env",
            "source",
            "search_envelope",
            "promotion_envelope",
        },
        "target",
    )
    target_name = _nonempty(
        target.get("harness", target.get("runtime", "custom")), "target.harness"
    )
    if target_name not in TARGETS and target.get("runtime") not in TARGETS:
        raise UnifiedSpecificationError(f"unsupported target harness {target_name!r}")
    artifact = _copy_mapping(merged.get("artifact"), "artifact")
    _reject_unknown(
        artifact,
        {
            "kind",
            "source",
            "prompt",
            "skill",
            "workflow",
            "workspace",
            "revision",
            "entrypoint",
            "agent",
            "constraints",
            "immutable",
            "edit_route",
            "edit_scope",
        },
        "artifact",
    )
    artifact_kind = _nonempty(artifact.get("kind"), "artifact.kind")
    if artifact_kind not in ARTIFACTS:
        raise UnifiedSpecificationError(f"unsupported artifact kind {artifact_kind!r}")
    if method in METHOD_EDIT_SCOPES:
        expected_scope = METHOD_EDIT_SCOPES[method]
        if artifact.get("edit_scope", expected_scope) != expected_scope:
            raise UnifiedSpecificationError(
                f"{method} edits {expected_scope}, not another method's scope"
            )
        inferred_route = (
            "candidate_ts"
            if (
                method == "meta_harness"
                and target_name == "pi"
                and artifact_kind == "source"
                and not artifact.get("source", {}).get("entrypoint", "").endswith(".txt")
                and artifact.get("source", {}).get("edit_scope", "entrypoint") == "entrypoint"
            )
            else "vanilla"
        )
        route = artifact.get("edit_route", inferred_route)
        if route not in {"vanilla", "candidate_ts"}:
            raise UnifiedSpecificationError("artifact.edit_route must be vanilla or candidate_ts")
        if route == "candidate_ts" and target_name != "pi":
            raise UnifiedSpecificationError("candidate_ts requires the Pi target")
        artifact["edit_route"] = route
        artifact["edit_scope"] = expected_scope
        if (
            method == "meta_harness"
            and artifact_kind == "source"
            and "edit_route" in declared.get("artifact", {})
        ):
            profile = "full_harness" if route == "vanilla" else "entrypoint"
            source_spec = artifact.setdefault("source", {})
            if source_spec.get("edit_scope", profile) != profile:
                raise UnifiedSpecificationError(
                    "artifact.edit_route conflicts with source.edit_scope"
                )
            source_spec["edit_scope"] = profile
        if method == "aflow" and route == "candidate_ts" and artifact.get("workflow") is None:
            raise UnifiedSpecificationError(
                "AFlow candidate_ts requires the workflow configuration table"
            )
    optimizer = _copy_mapping(merged.get("optimizer"), "optimizer")
    _reject_unknown(
        optimizer,
        {
            "iterations",
            "steps",
            "batch_size",
            "max_trials",
            "objective",
            "proposer",
            "reflection",
            "diagnosis",
            "budget",
            "engine",
            "root",
            "mutable_paths",
            "role_description",
            "evaluation",
            "combee",
            "candidate_selection_strategy",
            "feedback",
            "rounds",
            "sample",
            "validation_rounds",
            "check_convergence",
            "proposal_attempt_limit",
            "execution_mode",
        },
        "optimizer",
    )
    internal_models = _copy_mapping(merged.get("internal_models"), "internal_models")
    _reject_unknown(
        internal_models,
        {"proposer", "reflection", "critic", "analyst"},
        "internal_models",
    )
    search = _copy_mapping(merged.get("search"), "search")
    _reject_unknown(
        search,
        {
            "iterations",
            "steps",
            "batch_size",
            "max_trials",
            "parent",
            "frontier",
            "merge",
            "repair",
            "stopping",
            "search",
            "promotion",
        },
        "search",
    )
    training = _copy_mapping(merged.get("training"), "training")
    if method == "dpo":
        from alphahebe.workflows.baselines.offline import DPO_TRAINING_KEYS

        training_keys = DPO_TRAINING_KEYS
    else:
        training_keys = {
            "backend",
            "preference_data",
            "reference_model",
            "reference_revision",
            "reference_cache",
            "checkpoint",
            "python",
            "gpu",
            "harness",
            "harness_config",
            "timeout_seconds",
            "library_path",
            "allocator_strategy",
            "distributed",
            "total_steps",
            "learning_rate",
            "micro_batch_size",
            "max_prompt_tokens",
            "max_rollout_logprob_error",
            "max_new_tokens",
            "temperature",
            "seed",
            "group_size",
            "device",
            "selection",
            "lora",
            "beta",
            "checkpoint_dir",
            "replay_rollout_routes",
            "codapo",
        }
    _reject_unknown(training, training_keys, "training")
    measurement = _copy_mapping(merged.get("measurement"), "measurement")
    _reject_unknown(
        measurement,
        {
            "search_samples",
            "promotion_samples",
            "repeats",
            "concurrency",
            "timeout_seconds",
            "retention",
            "engineering",
            "search_only",
            "solution_rounds",
            "solution_start",
            "benchmark",
            "search",
            "promotion",
        },
        "measurement",
    )
    if "search_only" in measurement and type(measurement["search_only"]) is not bool:
        raise UnifiedSpecificationError("measurement.search_only must be boolean")
    if "solution_rounds" in measurement:
        if method not in OPTIMIZATION_METHODS:
            raise UnifiedSpecificationError(
                "solution_rounds requires a harness optimization method"
            )
        value = measurement["solution_rounds"]
        if type(value) is not int or value < 1:
            raise UnifiedSpecificationError("solution_rounds requires a positive integer")
    if "solution_start" in measurement:
        if (
            measurement["solution_start"] not in ("original", "best")
            or method not in OPTIMIZATION_METHODS
        ):
            raise UnifiedSpecificationError(
                "solution_start requires a harness optimization method and original or best"
            )
        configuration = measurement.get("search", {}).get("configuration", {})
        if "solution_rounds" not in measurement and not (
            configuration.get("benchmark_name") == "ale_bench"
            and configuration.get("ale_feedback") is not None
        ):
            raise UnifiedSpecificationError(
                "solution_start requires solution_rounds or native ALE feedback"
            )
    if measurement.get("search_only") and (method != "meta_harness" or "promotion" in measurement):
        raise UnifiedSpecificationError(
            "search_only requires Meta-Harness without a promotion envelope"
        )
    resume = _copy_mapping(merged.get("resume"), "resume")
    _reject_unknown(resume, {"enabled", "policy", "identity"}, "resume")
    output = _copy_mapping(merged.get("output"), "output")
    _reject_unknown(output, {"run_id", "root", "retention"}, "output")
    budgets = _validate_budget(_copy_mapping(merged.get("budgets"), "budgets"))
    run_budget = _copy_mapping(merged.get("run_budget"), "run_budget")
    if run_budget:
        from alphahebe.runs.budget import RunBudget

        run_budget = RunBudget.from_config(run_budget).as_dict()
    if merged.get("pipeline"):
        from alphahebe.workflows.fixed.config import parse_pipeline_config

        parse_pipeline_config(merged["pipeline"], base_dir=Path(base_dir or "."))
    for label, value in (
        ("target", target),
        ("artifact", artifact),
        ("optimizer", optimizer),
        ("internal_models", internal_models),
        ("training", training),
        ("measurement", measurement),
    ):
        _reject_credentials(value, label)

    if method in OPTIMIZATION_METHODS and mode != "optimization":
        raise UnifiedSpecificationError(f"method {method!r} requires mode=optimization")
    if method in TRAINING_METHODS and mode != "training":
        raise UnifiedSpecificationError(f"method {method!r} requires mode=training")
    if method == "agent_driven" and mode != "agent":
        raise UnifiedSpecificationError("agent_driven requires mode=agent")
    if method == "meta_harness" and not measurement.get("engineering"):
        if artifact_kind != "source":
            raise UnifiedSpecificationError("meta_harness requires artifact.kind=source")
        source_spec = _copy_mapping(artifact.get("source"), "artifact.source")
        _reject_unknown(source_spec, {"workspace", "entrypoint", "edit_scope"}, "artifact.source")
        scope = source_spec.get("edit_scope", "entrypoint")
        if scope not in {"entrypoint", "full_harness"}:
            raise UnifiedSpecificationError("Unknown Meta-Harness source edit scope")
        if scope == "full_harness" and (
            target_name != "pi" or not str(source_spec.get("entrypoint", "")).endswith(".json")
        ):
            raise UnifiedSpecificationError(
                "Full harness scope requires Pi and a JSON bundle entry"
            )
        if any(
            not isinstance(source_spec.get(key), str) or not source_spec[key]
            for key in ("workspace", "entrypoint")
        ):
            raise UnifiedSpecificationError(
                "meta_harness requires artifact.source.workspace and entrypoint"
            )
    if legacy is None and set(artifact) & {"workspace", "revision", "entrypoint"}:
        raise UnifiedSpecificationError(
            "Use artifact.source; revision is derived from the clean checkout"
        )
    if method == "aflow" and artifact_kind != "workflow":
        raise UnifiedSpecificationError("aflow requires artifact.kind=workflow")
    if method == "aflow" and legacy is None and artifact.get("workflow") is None:
        raise UnifiedSpecificationError("aflow requires artifact.workflow as its editable graph")
    if method in {"gepa", "textgrad"} and artifact_kind != "prompt":
        raise UnifiedSpecificationError(f"{method} requires artifact.kind=prompt")
    if method == "skillopt" and legacy is None:
        if artifact_kind != "skill":
            raise UnifiedSpecificationError("skillopt requires artifact.kind=skill")
        from alphahebe.artifacts.skill import validate_skill

        validate_skill(artifact.get("skill"))
    if method == "dpo" and (
        not training.get("preference_data")
        or not training.get("reference_model")
        or not training.get("reference_cache")
    ):
        raise UnifiedSpecificationError(
            "dpo requires training.preference_data, training.reference_model and "
            "training.reference_cache; "
            "no automatic preference sampler is provided"
        )
    if method in {"none", "agent_driven"} and optimizer:
        raise UnifiedSpecificationError(f"{method} does not consume optimizer settings")
    if (
        legacy is None
        and method in {"gepa", "aflow", "textgrad", "skillopt"}
        and not (internal_models.get("reflection") or optimizer.get("reflection"))
        and not (measurement.get("engineering") and internal_models.get("proposer"))
    ):
        raise UnifiedSpecificationError(f"{method} requires internal_models.reflection")
    if method == "meta_harness" and not (
        internal_models.get("proposer") or optimizer.get("proposer")
    ):
        raise UnifiedSpecificationError("meta_harness requires an explicit proposer model")
    if measurement.get("promotion_samples") is None:
        measurement["promotion_samples"] = measurement.get("search_samples", 1)
    for key in ("search_samples", "promotion_samples", "repeats"):
        if key in measurement:
            measurement[key] = _positive(measurement[key], f"measurement.{key}")
    if "concurrency" in measurement:
        measurement["concurrency"] = _positive(
            measurement["concurrency"], "measurement.concurrency"
        )
    if "timeout_seconds" in measurement:
        value = measurement["timeout_seconds"]
        if value is not None:
            measurement["timeout_seconds"] = _optional_positive(
                value, "measurement.timeout_seconds", float_value=True
            )
    for key in ("iterations", "max_trials", "batch_size"):
        if key in search:
            search[key] = _positive(search[key], f"search.{key}")
    if type(resume.get("enabled")) is not bool:
        raise UnifiedSpecificationError("resume.enabled must be boolean")
    if resume.get("enabled") and resume.get("policy") != "reject_identity_change":
        raise UnifiedSpecificationError("resume.policy must be reject_identity_change")
    capabilities = _capabilities(
        method, target, artifact, training, bool(measurement.get("engineering"))
    )
    if capabilities[0].status == "unsupported":
        raise UnifiedSpecificationError(capabilities[0].reason or "unsupported capability")

    return UnifiedPlan(
        method=method,
        mode=mode,
        target=target,
        artifact=artifact,
        optimizer=optimizer,
        internal_models=internal_models,
        search=search,
        training=training,
        measurement=measurement,
        resume=resume,
        output=output,
        budgets=budgets,
        requested=copy.deepcopy(dict(raw)),
        declared=declared,
        base_dir=str(Path(base_dir or ".").resolve()),
        pipeline=_copy_mapping(merged.get("pipeline"), "pipeline"),
        campaign=_copy_mapping(merged.get("campaign"), "campaign"),
        run_budget=run_budget,
        legacy=legacy,
        capabilities=capabilities,
    )


def capability_matrix() -> list[dict[str, Any]]:
    """Return the checked-in method capability inventory."""

    rows: list[dict[str, Any]] = []
    for method in METHODS:
        if method in {"none", "agent_driven"}:
            artifacts = ("none",)
        elif method == "meta_harness":
            artifacts = ("source",)
        elif method == "aflow":
            artifacts = ("workflow",)
        elif method == "skillopt":
            artifacts = ("skill",)
        elif method in {"sft", "grpo", "codapo", "dpo"}:
            artifacts = ("model",)
        else:
            artifacts = ("prompt",)
        targets = (
            ("checkpoint",)
            if method == "dpo"
            else ("terminus2", "mini_swe_agent")
            if method == "tthe_frozen"
            else ("pipeline",)
            if method == "agent_driven"
            else ("pi", "deepseek_harness", "opencode")
        )
        for target in targets:
            for artifact in artifacts:
                status = "experimental"
                reason = None
                if method in {"textgrad", "skillopt", "aflow"}:
                    status = "experimental"
                if method == "dpo":
                    status, reason = (
                        "blocked",
                        "requires the installed offline-DPO backend and explicit preference cache",
                    )
                if method == "meta_harness" and target == "opencode":
                    reason = "Text-only .txt prompt source; executable replacement is unsupported"
                if method == "tthe_frozen":
                    reason = "Requires engineering Train/Validation/Test envelopes"
                backend = (
                    "verl-offline"
                    if method == "dpo"
                    else "verl"
                    if method in {"sft", "grpo", "codapo"}
                    else "improver"
                    if method == "agent_driven"
                    else "controller"
                    if method == "none"
                    else "diana"
                )
                rows.append(
                    MethodCapability(
                        method, target, artifact, backend, status, method, reason
                    ).as_dict()
                )
    return rows


def option_ledger() -> list[dict[str, Any]]:
    """The implemented public controls and their existing enforcement owners."""
    rows = [
        ("target.model", None, "runner._agent_material / model worker", "all native targets"),
        (
            "target.config",
            {},
            "Diana target harness parser",
            "solver controls, fixed across comparisons",
        ),
        (
            "target.config.shell_mode",
            "persistent; explicit subprocess required for native macOS",
            "Diana native validator / official DeepSeek SDK plugin composition",
            "DeepSeek only; fixed shell semantics, not optimizer configuration",
        ),
        (
            "target.config.request_retries",
            "SDK default: 5 normal retries",
            "DeepSeek llm-deepseek.retryPolicy.maxRetries",
            "DeepSeek only; nonnegative integer; outer task deadline remains active",
        ),
        (
            "target.config.stream_idle_timeout",
            "SDK default: 48 hours; bounded by the task deadline",
            "DeepSeek llm-deepseek.streamIdleTimeoutMs",
            "DeepSeek only; explicit seconds must be positive and within target timeout",
        ),
        (
            "target.config.enable_thinking",
            "endpoint default when omitted",
            "Diana OpenCode model options / DeepSeek official SDK extension registry",
            "explicit boolean chat_template_kwargs.enable_thinking; "
            "DeepSeek rejects conflicting reasoning",
        ),
        (
            "artifact.prompt",
            None,
            "ConfigurationArtifactAdapter",
            "GEPA/TextGrad prompt slot",
        ),
        (
            "artifact.source",
            None,
            "SourceMutationPolicy",
            "Meta-Harness entrypoint or explicit full_harness bundle",
        ),
        (
            "artifact.skill",
            None,
            "PackagedSkillAgent",
            "SkillOpt skill instructions; base prompt fixed",
        ),
        (
            "artifact.edit_route",
            "method adapter",
            "dispatch._native_composition",
            "vanilla or candidate_ts",
        ),
        (
            "artifact.edit_scope",
            "method definition",
            "compile_config",
            "harness/workflow/prompt/skill",
        ),
        ("optimizer.mutable_paths", None, "optimize._aflow_policy", "AFlow bounded configuration"),
        ("optimizer", {}, "native optimizer constructor", "selected native algorithm only"),
        ("internal_models.reflection", None, "OpenAIMessageLLM", "GEPA/TextGrad/SkillOpt/AFlow"),
        ("internal_models.proposer", None, "native source proposer", "Meta-Harness"),
        ("search.iterations", 1, "steps/iterations/rounds of selected method", "native search"),
        ("search.max_trials", 1, "TrialBudget", "complete public search envelopes"),
        ("search.batch_size", 1, "TextGrad/SkillOpt minibatch", "prompt methods only"),
        ("measurement.search_samples", 1, "EvaluationEnvelope.num_samples", "search"),
        (
            "measurement.promotion_samples",
            1,
            "EvaluationEnvelope.num_samples",
            "independent promotion",
        ),
        ("measurement.search", None, "DianaExecutor", "public search authority"),
        ("measurement.promotion", None, "DianaExecutor", "protected controller authority"),
        ("budgets.solver_calls", 200, "ComputeBudget.task_calls", "method sampler invocations"),
        ("budgets.target_measurements", 400, "ComputeBudget.verify_calls", "method verifier calls"),
        ("budgets.reflection_calls", 40, "ComputeBudget.reflection_calls", "internal reflection"),
        (
            "budgets.output_tokens",
            None,
            "dispatch explicit shared completion ceiling",
            "explicit upper cap; omitted preserves solver/reflection settings",
        ),
        (
            "budgets.wall_seconds",
            1800,
            "ComputeBudget.wall_time_s",
            "method deadline, not outer campaign",
        ),
        (
            "training",
            None,
            "existing TrainingSpec / offline DPO recipe",
            "method-specific supported controls",
        ),
        ("training.preference_data", None, "DPO row identity preflight", "offline DPO"),
        (
            "training.reference_cache",
            None,
            "PairedPreferenceDataset",
            "cached parquet with refmeta sidecar",
        ),
        (
            "pipeline",
            None,
            "parse_pipeline_config / run_pipeline",
            "agent_driven canonical controls",
        ),
        (
            "resume",
            False,
            "exact plan identity and native journals",
            "GEPA/Meta-Harness/AFlow only",
        ),
    ]
    from dataclasses import MISSING, fields
    from inspect import Parameter, signature

    from alphahebe.integrations.pi import PiOptimizerConfig
    from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
    from alphahebe.integrations.providers.openai import OpenAIMessageLLM
    from alphahebe.workflows.baselines.config import BenchmarkSpec, ModelSpec, TrainingSpec
    from alphahebe.workflows.baselines.offline import DPO_CONTROL_BINDINGS

    rows.extend(
        (
            f"training.{name}",
            default,
            f"verl DPO {path}"
            + (
                " + engine.seed; trainer RNG initialization and DistributedSampler"
                if name == "seed"
                else ""
            ),
            "offline DPO; global batches count pairs, microbatches count flattened sequences",
        )
        for name, (path, default) in DPO_CONTROL_BINDINGS.items()
    )

    rows.extend(
        [
            ("target.harness", "pi", "load_target", "native target selection"),
            (
                "target.runtime",
                "diana",
                "dispatch._legacy_from_unified / runner._agent_material",
                "Pi/DeepSeek native runtime; OpenCode process maps host, "
                "docker/podman map controller_mode",
            ),
            (
                "target.image",
                None,
                "runner._agent_material / runner._image_id",
                "Pi/DeepSeek image; OpenCode controller_image, exclusive with prepared_runtime",
            ),
            ("target.image_env", None, "runner._image_id", "container image binding"),
            (
                "target.config.token_budget_notice",
                "harness default; true in task examples",
                "Diana Runner / TokenBudgetNoticeProxy",
                "request-local rendered token counts; requires context_window and /tokenize",
            ),
            (
                "target.config.context_window",
                131072,
                "Diana Runner / TokenBudgetNoticeProxy and native harness",
                "solver context capacity; does not expand a fixed response ceiling",
            ),
            (
                "target.config.controller_mode",
                "host",
                "Diana OpenCode public validate_config / OpenCodeAgent.setup",
                "OpenCode only; host/docker/podman, must agree with target.runtime alias",
            ),
            (
                "target.config.prepared_runtime",
                None,
                "Diana OpenCode public validate_config / OpenCodeAgent.setup",
                "OpenCode Podman prepared receipt; excludes another image authority",
            ),
            (
                "measurement.solution_rounds",
                "disabled unless configured",
                "Diana MathEvolution block driver",
                "sequential solves per math harness measurement",
            ),
            (
                "measurement.solution_start",
                "original",
                "Diana math/ALE best-solution state",
                "original upstream seed or best valid prior search solution",
            ),
            (
                "measurement.concurrency",
                1,
                "Diana ExperimentConfig.max_concurrent",
                "target samples",
            ),
            (
                "measurement.timeout_seconds",
                "owner default",
                "EvaluationEnvelope.timeout_seconds",
                "complete evaluation envelope; null disables only this timeout",
            ),
            (
                "campaign",
                None,
                "parse_campaign_config / run_campaign",
                "existing numeric campaign; exclusive with pipeline",
            ),
            (
                "campaign.max_turns",
                1,
                "ImproverCampaign",
                "numeric entry supports one decision session",
            ),
            (
                "campaign.budget",
                None,
                "ImprovementBudget / ImproverToolBackend",
                "persistent campaign calls/jobs/measurements/training/deadline",
            ),
            (
                "run_budget",
                {},
                "RunBudget / RunBudgetLedger",
                "native experiment, independent of method budget",
            ),
        ]
    )
    for prefix, owner, scope, cls in (
        (
            "target.model",
            "load_target / runner._agent_material",
            "baseline and native targets",
            ModelSpec,
        ),
        (
            "measurement.benchmark",
            "load_spec / runner._envelope_kwargs",
            "canonical benchmark route",
            BenchmarkSpec,
        ),
        (
            "training",
            "TrainingSpec / ModelTrainingRequest / VerlTrainingBackend",
            "SFT/GRPO/CoDaPO",
            TrainingSpec,
        ),
        (
            "pipeline.models.optimizer",
            "PiOptimizerConfig / PiOptimizerSession",
            "Pi fixed pipeline",
            PiOptimizerConfig,
        ),
        (
            "internal_models.proposer.runtime",
            "PiOptimizerConfig / PiCodeProposer",
            "Meta-Harness Pi proposer",
            PiOptimizerConfig,
        ),
        (
            "pipeline.models.optimizer",
            "ChatOptimizerConfig / ChatOptimizerSession",
            "bounded-chat fixed pipeline",
            ChatOptimizerConfig,
        ),
        (
            "campaign.decision",
            "PiOptimizerConfig / PiSdkRuntime",
            "numeric Pi campaign decision",
            PiOptimizerConfig,
        ),
        (
            "campaign.optimizer",
            "PiOptimizerConfig / NumericImprovementJobs",
            "numeric Pi job optimizer",
            PiOptimizerConfig,
        ),
    ):
        for item in fields(cls):
            default = (
                item.default if item.default is not MISSING else "owner required/default factory"
            )
            rows.append((f"{prefix}.{item.name}", default, owner, scope))
    for name, parameter in signature(OpenAIMessageLLM).parameters.items():
        if name == "client":
            continue
        default = parameter.default if parameter.default is not Parameter.empty else "required"
        rows.append(
            (
                f"internal_models.reflection.{name}",
                default,
                "OpenAIMessageLLM",
                "native reflection; optimizer.reflection is an exclusive alternative",
            )
        )
    for name, default in {
        "background": None,
        "cache_evaluation": False,
        "candidate_selection_strategy": "pareto",
        "objective": "native GEPA objective",
        "reflection_minibatch_size": 1,
        "reflection_strategy": "standard",
        "evaluation.parallel": False,
        "evaluation.max_workers": 1,
        "combee.duplication_factor": 2,
        "combee.batch_reflection": True,
        "combee.require_concurrent_transport": False,
        "combee.map_prompt_template": None,
        "combee.aggregation_prompt_template": None,
        "combee.retry.cache_completed_calls": True,
        "combee.retry.restore_rng_on_failure": True,
        "combee.batch_controller": None,
    }.items():
        rows.append(
            (
                f"optimizer.engine.{name}",
                default,
                "gepa.engine.validate_options / optimize_text",
                "GEPA workflow; parallel evaluation and external checkpoints excluded",
            )
        )
    for name, default in {
        "role_description": "native TextGrad prompt role",
        "strategy_skill": None,
    }.items():
        rows.append(
            (
                f"optimizer.engine.{name}",
                default,
                "textgrad.optimize_text",
                "TextGrad; installed dependency-feedback binding",
            )
        )
    for name in (
        "diagnosis",
        "mutation",
        "acceptance",
        "search.parent_selection",
        "search.task_selection",
        "search.admission",
        "search.continuation",
        "max_sessions",
    ):
        rows.append(
            (
                f"pipeline.skill_bindings.{name}",
                "explicit when enabled",
                "skills.bindings.compile_bindings / optimizer.stages",
                "ordered fixed workflow phase mode; one frozen executable strategy",
            )
        )
    rows.append(
        (
            "optimizer.execution_mode",
            "reference",
            "AFlowWorkflowOptimizer",
            "AFlow; reference scheduler with original or component round; steps reject resume",
        )
    )
    rows.append(
        (
            "optimizer.engine.execution_mode",
            "reference",
            "skillopt.optimize_text",
            "SkillOpt; reference trainer or component steps; steps reject resume",
        )
    )
    for name in (
        "search_measurements",
        "promotion_measurements",
        "reflection_calls",
        "proposer_calls",
        "diagnostics",
        "wall_seconds",
    ):
        rows.append(
            (
                f"run_budget.{name}",
                None,
                "RunBudgetLedger",
                "null means unlimited outer capacity; method limits remain active",
            )
        )
    for name in (
        "improver_calls",
        "diagnostics",
        "optimizer_calls",
        "target_measurements",
        "training_steps",
        "wall_seconds",
    ):
        rows.append(
            (
                f"campaign.budget.{name}",
                "ImprovementBudget default",
                "CampaignLedger",
                "numeric capability forbids training; caller budget and deadline persist",
            )
        )
    return [
        dict(key=key, default=default, consumer=owner, applies_to=scope)
        for key, default, owner, scope in rows
    ]


def write_plan(plan: UnifiedPlan, output: str | Path) -> Path:
    """Persist requested and resolved identities without starting execution."""

    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    existing = root / "resolved-plan.json"
    if existing.is_file():
        previous = json.loads(existing.read_text())
        if previous.get("schema") != UNIFIED_SCHEMA or digest(previous) != digest(plan.resolved):
            raise UnifiedSpecificationError(
                "output already belongs to a different resolved plan; use a new directory"
            )
    write_json(root / "requested-config.json", plan.requested)
    write_json(root / "resolved-plan.json", plan.resolved)
    write_json(root / "capability-matrix.json", capability_matrix())
    write_json(root / "option-ledger.json", option_ledger())
    return root / "resolved-plan.json"


class BudgetLedger:
    """Small persistent ledger used by adapters and resumable runs.

    A completed or failed call is never silently converted into an available
    slot. Unknown outcomes remain ``in_flight`` until an explicit reconciliation
    record is written by the owning adapter.
    """

    def __init__(self, limits: BudgetSpec, *, path: str | Path | None = None) -> None:
        self.limits = limits
        self.path = Path(path) if path is not None else None
        self.state = {
            "limits": limits.as_dict(),
            "reserved": {},
            "completed": {},
            "failed": {},
            "in_flight": {},
        }
        if self.path and self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state.get("limits") != limits.as_dict():
                raise UnifiedSpecificationError("persisted budget limits changed")

    def _limit(self, name: str) -> int | float | None:
        return self.limits.as_dict().get(name)

    def _used(self, name: str) -> int | float:
        settled = sum(float(self.state[group].get(name, 0)) for group in ("completed", "failed"))
        return settled + sum(
            float(record["amount"])
            for record in self.state["in_flight"].values()
            if record["name"] == name
        )

    def reserve(self, name: str, amount: float = 1, *, call_id: str | None = None) -> str:
        if name not in BudgetSpec.__dataclass_fields__:
            raise UnifiedSpecificationError(f"unknown budget counter {name!r}")
        if isinstance(amount, bool) or not math.isfinite(amount) or amount <= 0:
            raise ValueError("reservation amount must be positive")
        limit = self._limit(name)
        if limit is not None and self._used(name) + amount > limit:
            raise CapabilityBlocked(f"budget {name} exhausted before dispatch")
        key = call_id or uuid.uuid4().hex
        if key in self.state["in_flight"] or key in self.state.get("settled_calls", {}):
            raise UnifiedSpecificationError(f"duplicate budget call {key!r}")
        self.state["reserved"][name] = self.state["reserved"].get(name, 0) + amount
        self.state["in_flight"][key] = {"name": name, "amount": amount}
        self.flush()
        return key

    def settle(self, call_id: str, *, outcome: str) -> None:
        if outcome not in {"complete", "failed", "unknown"}:
            raise UnifiedSpecificationError("invalid budget outcome")
        record = self.state["in_flight"].get(call_id)
        if record is None:
            raise UnifiedSpecificationError(f"unknown budget call {call_id!r}")
        if outcome == "unknown":
            self.flush()
            return
        del self.state["in_flight"][call_id]
        self.state.setdefault("settled_calls", {})[call_id] = outcome
        name, amount = record["name"], record["amount"]
        self.state["reserved"][name] = self.state["reserved"].get(name, 0) - amount
        bucket = "completed" if outcome == "complete" else "failed"
        self.state[bucket][name] = self.state[bucket].get(name, 0) + amount
        self.flush()

    def flush(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.path.write_text(json.dumps(self.state, sort_keys=True, indent=2) + "\n")


def build_legacy_spec(plan: UnifiedPlan):
    """Convert a unified plan to the existing BaselineSpec when possible."""

    if plan.legacy is None:
        raise UnifiedSpecificationError(
            "plan did not originate from a shipped legacy baseline config"
        )
    from alphahebe.workflows.baselines.config import load_spec

    return load_spec(plan.legacy)


__all__ = [
    "ARTIFACTS",
    "METHODS",
    "OPTIMIZATION_METHODS",
    "TRAINING_METHODS",
    "UNIFIED_SCHEMA",
    "BudgetLedger",
    "BudgetSpec",
    "CapabilityBlocked",
    "MethodAdapter",
    "MethodCapability",
    "UnifiedPlan",
    "UnifiedSpecificationError",
    "apply_overrides",
    "build_legacy_spec",
    "capability_matrix",
    "compile_config",
    "option_ledger",
    "write_plan",
]

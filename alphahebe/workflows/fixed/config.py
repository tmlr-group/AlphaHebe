"""Compile a declared pipeline recipe without importing adapters or running models.

Public blocks have one strict schema. Adapter ``options`` remain JSON data until
composition validates them against the selected adapter. Credential references
are serialized; credential values are never accepted or read here.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from urllib.parse import urlsplit

import yaml

from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
from alphahebe.optimization.lifecycle.strategies import parse_features

_SCHEMA = "alphahebe.pipeline.v1"
_PI_KEYS = {field.name for field in fields(PiOptimizerConfig)}
_CHAT_KEYS = {field.name for field in fields(ChatOptimizerConfig)}
_SECRET_KEYS = {
    "apikey",
    "token",
    "password",
    "secret",
    "clientsecret",
    "authorization",
    "xapikey",
    "cookie",
    "accesstoken",
    "refreshtoken",
}


class PipelineConfigError(ValueError):
    """The declared recipe cannot be composed as requested."""


class _RecipeLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise PipelineConfigError("YAML configuration keys must be strings")
        if key in result:
            raise PipelineConfigError(f"Duplicate YAML configuration key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_RecipeLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _json_data(value, label):
    """Refuse non-JSON values and credentials before constructing any identity."""
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise PipelineConfigError(f"{label} keys must be strings")
            if key in {"credential_env", "scorer_credential_env"}:
                if not isinstance(item, Mapping) or any(
                    not isinstance(name, str)
                    or not name
                    or not isinstance(reference, str)
                    or not reference.isidentifier()
                    for name, reference in item.items()
                ):
                    raise PipelineConfigError(
                        f"{label}.{key} must map credential names to environment variable names"
                    )
                result[key] = dict(item)
                continue
            normalized = "".join(character for character in key.casefold() if character.isalnum())
            if normalized in _SECRET_KEYS:
                raise PipelineConfigError(
                    f"{label}.{key} contains a credential value; "
                    "use an environment/auth-file reference"
                )
            result[key] = _json_data(item, f"{label}.{key}")
        return result
    if isinstance(value, list):
        return [_json_data(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise PipelineConfigError(f"{label} must contain only finite JSON values")


def _block(value, label, allowed, required=()):
    if not isinstance(value, dict):
        raise PipelineConfigError(f"{label} must be a mapping")
    unknown = set(value) - set(allowed)
    missing = set(required) - set(value)
    if unknown:
        raise PipelineConfigError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")
    if missing:
        raise PipelineConfigError(f"Missing {label} fields: {', '.join(sorted(missing))}")
    return value


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise PipelineConfigError(f"{label} must be nonempty text")
    return value


def _integer(value, label, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise PipelineConfigError(f"{label} must be an integer >= {minimum}")
    return value


def _number(value, label, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise PipelineConfigError(f"{label} must be finite numeric data")
    if (positive and value <= 0) or (not positive and value < 0):
        raise PipelineConfigError(f"{label} must be {'positive' if positive else 'nonnegative'}")
    return value


def _boolean(value, label):
    if type(value) is not bool:
        raise PipelineConfigError(f"{label} must be a boolean")
    return value


def _choice(value, label, choices):
    if not isinstance(value, str) or value not in choices:
        raise PipelineConfigError(f"{label} must be one of {', '.join(sorted(choices))}")
    return value


def _path(value, label, base):
    path = Path(_text(value, label)).expanduser()
    return os.path.abspath(path if path.is_absolute() else base / path)


def _endpoint(value, label):
    try:
        url = urlsplit(_text(value, label))
    except ValueError as exc:
        raise PipelineConfigError(
            f"{label} must be an HTTP(S) endpoint without credentials"
        ) from exc
    if (
        url.scheme not in {"http", "https"}
        or not url.netloc
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise PipelineConfigError(f"{label} must be an HTTP(S) endpoint without credentials")


def _optimizer_model(value, label, base):
    if isinstance(value, dict) and value.get("runtime") == "bounded-chat":
        _block(value, label, _CHAT_KEYS, {"model", "base_url", "tokenizer_path", "context_window"})
        _endpoint(value["base_url"], f"{label}.base_url")
        value["tokenizer_path"] = Path(
            _path(value["tokenizer_path"], f"{label}.tokenizer_path", base)
        )
        try:
            config = ChatOptimizerConfig(**value)
        except (TypeError, ValueError, AttributeError) as exc:
            raise PipelineConfigError(f"Invalid {label}: {exc}") from exc
        return {
            key: str(item) if isinstance(item, Path) else item
            for key, item in asdict(config).items()
        }
    return _pi_model(value, label, base)


def _pi_model(value, label, base):
    _block(value, label, _PI_KEYS, {"provider", "model"})
    for name in ("provider", "model", "node", "api", "thinking_level"):
        if name in value:
            _text(value[name], f"{label}.{name}")
    for name in ("api_key_env", "base_url", "http_proxy"):
        if name in value and value[name] is not None:
            _text(value[name], f"{label}.{name}")
    if value.get("base_url") is not None:
        _endpoint(value["base_url"], f"{label}.base_url")
    for name in ("sdk_path", "sdk_lock_path", "codex_auth_file"):
        if value.get(name) is not None:
            value[name] = Path(_path(value[name], f"{label}.{name}", base))
    if "node" in value and "/" in value["node"]:
        value["node"] = _path(value["node"], f"{label}.node", base)
    try:
        config = PiOptimizerConfig(**value)
    except (TypeError, ValueError, AttributeError) as exc:
        raise PipelineConfigError(f"Invalid {label}: {exc}") from exc
    return {
        key: str(item) if isinstance(item, Path) else item for key, item in asdict(config).items()
    }


def _search(value, features=None):
    _block(
        value,
        "search",
        {
            "method",
            "kind",
            "iterations",
            "max_trials",
            "max_tool_calls",
            "revision",
            "scoring",
            "batches",
            "session_retry_limit",
            "controller_session_rollover",
        },
    )
    if "kind" in value:
        _choice(value["kind"], "search.kind", {"workflow", "model"})
    value.setdefault("method", "model" if value.get("kind") == "model" else "auto")
    _choice(value["method"], "search.method", {"auto", "gepa", "meta-harness", "model"})
    for key, default in (("iterations", 1), ("max_trials", 16), ("max_tool_calls", 256)):
        value.setdefault(key, default)
        _integer(value[key], f"search.{key}")
    value.setdefault("session_retry_limit", 0)
    _integer(value["session_retry_limit"], "search.session_retry_limit", minimum=0)
    value.setdefault("controller_session_rollover", False)
    _boolean(value["controller_session_rollover"], "search.controller_session_rollover")

    revision = _block(
        value.setdefault("revision", {}),
        "search.revision",
        {
            "strategy",
            "max_revisions",
        },
    )
    revision.setdefault("strategy", "feedback-only")
    revision.setdefault("max_revisions", 0)
    _choice(
        revision["strategy"],
        "search.revision.strategy",
        {
            "feedback-only",
            "repair-until-pass",
            "sequential-repair",
        },
    )
    _integer(revision["max_revisions"], "search.revision.max_revisions", minimum=0)
    if revision["strategy"] == "feedback-only" and revision["max_revisions"]:
        raise PipelineConfigError("feedback-only does not consume search.revision.max_revisions")

    scoring = _block(
        value.setdefault("scoring", {}),
        "search.scoring",
        {field.name for field in fields(ScoringConfig)},
    )
    constructor = dict(scoring)
    for key in ("quality_bounds", "extra_quality_bounds"):
        if constructor.get(key) is not None:
            if not isinstance(constructor[key], list):
                raise PipelineConfigError(f"search.scoring.{key} must be a pair of endpoints")
            constructor[key] = tuple(constructor[key])
    try:
        config = ScoringConfig(**constructor)
    except (TypeError, ValueError) as exc:
        raise PipelineConfigError(f"Invalid search.scoring: {exc}") from exc
    value["scoring"] = json.loads(json.dumps(asdict(config)))

    batches = _block(
        value.setdefault("batches", {}),
        "search.batches",
        {
            "reflection_size",
            "extra_size",
            "module_selector",
            "use_merge",
        },
    )
    for key, default in (
        ("reflection_size", 1),
        ("extra_size", features.acceptance.extra_size if features else 0),
    ):
        batches.setdefault(key, default)
        _integer(batches[key], f"search.batches.{key}", minimum=0 if key == "extra_size" else 1)
    batches.setdefault(
        "module_selector", features.mutation.component_selection if features else "round_robin"
    )
    _choice(batches["module_selector"], "search.batches.module_selector", {"round_robin", "all"})
    batches.setdefault(
        "use_merge", any(option.search.merge for option in features.options) if features else False
    )
    _boolean(batches["use_merge"], "search.batches.use_merge")
    if config.requires_extra and not batches["extra_size"]:
        raise PipelineConfigError("Extra-task scoring requires positive search.batches.extra_size")
    return value


@dataclass(frozen=True)
class PipelineConfig:
    """A validated recipe with immutable serialized authority and copied views."""

    _encoded: str
    base_dir: Path

    @property
    def data(self):
        return json.loads(self._encoded)

    @property
    def identity(self):
        configuration = self.data
        configuration["run"].pop("resume")
        return {
            "schema": "alphahebe.pipeline-configuration.v2",
            "base_dir": str(self.base_dir),
            "configuration": configuration,
        }

    @property
    def run(self):
        return self.data["run"]

    @property
    def models(self):
        return self.data["models"]

    @property
    def task(self):
        return self.data["task"]

    @property
    def candidate(self):
        return self.data["candidate"]

    @property
    def execution(self):
        return self.data["execution"]

    @property
    def search(self):
        return self.data["search"]

    @property
    def acceptance(self):
        return self.data["acceptance"]

    @property
    def strategies(self):
        return self.data["strategies"]

    @property
    def optimizer_config(self):
        value = self.models["optimizer"]
        if value.get("runtime") == "bounded-chat":
            return ChatOptimizerConfig(**value)
        for key in ("sdk_path", "sdk_lock_path", "codex_auth_file"):
            if value[key] is not None:
                value[key] = Path(value[key])
        return PiOptimizerConfig(**value)


def parse_pipeline_config(value, *, base_dir=None):
    """Validate/copy JSON-compatible recipe data; no adapters or credentials are loaded."""
    try:
        data = _json_data(value, "pipeline")
    except RecursionError as exc:
        raise PipelineConfigError("Cyclic configuration values are unsupported") from exc
    _block(
        data,
        "pipeline",
        {
            "schema",
            "run",
            "models",
            "task",
            "candidate",
            "execution",
            "search",
            "acceptance",
            "strategies",
            "skill_bindings",
        },
        {"schema", "run", "models", "task", "candidate"},
    )
    if data["schema"] != _SCHEMA:
        raise PipelineConfigError(f"pipeline.schema must be {_SCHEMA}")
    base = Path.cwd() if base_dir is None else Path(os.path.abspath(Path(base_dir).expanduser()))

    run = _block(data["run"], "run", {"id", "output", "seed", "resume"}, {"id", "output"})
    _text(run["id"], "run.id")
    run["output"] = _path(run["output"], "run.output", base)
    run.setdefault("seed", 0)
    run.setdefault("resume", False)
    _integer(run["seed"], "run.seed", minimum=0)
    _boolean(run["resume"], "run.resume")

    models = _block(
        data["models"], "models", {"optimizer", "target", "initial_checkpoint"}, {"optimizer"}
    )
    models["optimizer"] = _optimizer_model(models["optimizer"], "models.optimizer", base)
    if "target" in models:
        target = _block(
            models["target"],
            "models.target",
            {
                "provider",
                "model",
                "base_url",
                "api_key_env",
                "backend",
                "options",
            },
            {"provider", "model"},
        )
        target.setdefault("backend", "openai")
        target.setdefault("options", {})
        for key in ("provider", "model", "backend"):
            _text(target[key], f"models.target.{key}")
        if not isinstance(target["options"], dict):
            raise PipelineConfigError("models.target.options must be a mapping")
        if target.get("api_key_env") is not None:
            if not _text(target["api_key_env"], "models.target.api_key_env").isidentifier():
                raise PipelineConfigError(
                    "models.target.api_key_env must name an environment variable"
                )
        if "base_url" in target:
            _endpoint(target["base_url"], "models.target.base_url")
        duplicate = set(target["options"]) & {"provider", "model", "base_url", "api_key_env"}
        if duplicate:
            raise PipelineConfigError(
                f"models.target.options duplicates model binding: {', '.join(sorted(duplicate))}"
            )
        if target["backend"] == "pi":
            binding = {
                key: value for key, value in target.items() if key not in {"backend", "options"}
            }
            canonical = _pi_model(
                {**binding, **target["options"]}, "models.target Pi configuration", base
            )
            target["options"] = {
                key: value
                for key, value in canonical.items()
                if key
                not in {
                    "provider",
                    "model",
                    "base_url",
                    "api_key_env",
                }
            }
    if "initial_checkpoint" in models:
        checkpoint = _block(
            models["initial_checkpoint"],
            "models.initial_checkpoint",
            {
                "directory",
                "format",
                "tokenizer_files",
                "template_files",
                "manifest",
            },
        )
        for key in ("directory", "manifest"):
            if key in checkpoint:
                checkpoint[key] = _path(checkpoint[key], f"models.initial_checkpoint.{key}", base)
        if ("directory" in checkpoint) == ("manifest" in checkpoint):
            raise PipelineConfigError(
                "initial_checkpoint requires exactly one of directory or manifest"
            )
        if "manifest" in checkpoint and set(checkpoint) != {"manifest"}:
            raise PipelineConfigError(
                "initial_checkpoint.manifest conflicts with a capture descriptor"
            )
        if "directory" in checkpoint:
            _text(checkpoint.get("format"), "models.initial_checkpoint.format")
            for key in ("tokenizer_files", "template_files"):
                if (
                    not isinstance(checkpoint.get(key), list)
                    or not checkpoint[key]
                    or any(not isinstance(x, str) or not x for x in checkpoint[key])
                ):
                    raise PipelineConfigError(
                        f"models.initial_checkpoint.{key} must be a nonempty list of paths"
                    )

    task = _block(
        data["task"], "task", {"adapter", "objective", "options"}, {"adapter", "objective"}
    )
    for key in ("adapter", "objective"):
        _text(task[key], f"task.{key}")
    candidate = _block(data["candidate"], "candidate", {"kind", "options"}, {"kind"})
    _choice(candidate["kind"], "candidate.kind", {"source", "prompt", "configuration", "model"})
    if candidate["kind"] == "model" and not {"target", "initial_checkpoint"} <= set(models):
        raise PipelineConfigError(
            "Model candidates require models.target and models.initial_checkpoint"
        )
    if candidate["kind"] != "model" and "initial_checkpoint" in models:
        raise PipelineConfigError("models.initial_checkpoint requires candidate.kind=model")
    execution_keys = (
        {"options"}
        if candidate["kind"] == "model"
        else {
            "options",
            "repeats",
            "workers",
            "timeout_seconds",
        }
    )
    execution = _block(data.setdefault("execution", {}), "execution", execution_keys)
    for block, label in ((task, "task"), (candidate, "candidate"), (execution, "execution")):
        options = block.setdefault("options", {})
        if not isinstance(options, dict):
            raise PipelineConfigError(f"{label}.options must be a mapping")
    if candidate["kind"] != "model":
        for key, default in (("repeats", 1), ("workers", 1)):
            execution.setdefault(key, default)
            _integer(execution[key], f"execution.{key}")
        execution.setdefault("timeout_seconds", 600)
        _number(execution["timeout_seconds"], "execution.timeout_seconds", positive=True)
    raw_search = data.setdefault("search", {})
    declared = data.get("strategies")
    features = None
    if "strategies" in data and not (
        declared is None and candidate["kind"] == "model" and raw_search.get("kind") == "model"
    ):
        if candidate["kind"] == "model":
            raise PipelineConfigError("Model checkpoint search rejects workflow-only strategies")
        if "method" in raw_search or set(raw_search.get("batches", {})) & {
            "extra_size",
            "module_selector",
            "use_merge",
        }:
            raise PipelineConfigError(
                "Explicit strategies conflict with legacy search.method/batches features"
            )
        try:
            features = parse_features(declared)
        except (ValueError, TypeError) as exc:
            raise PipelineConfigError(f"Invalid strategies: {exc}") from exc
    if "kind" in raw_search and raw_search["kind"] != (
        "model" if candidate["kind"] == "model" else "workflow"
    ):
        raise PipelineConfigError("search.kind conflicts with candidate.kind, exclusively")
    search = _search(raw_search, features)
    if (candidate["kind"] == "model") != (search["method"] == "model"):
        raise PipelineConfigError("candidate.kind=model requires search.method=model, exclusively")
    if candidate["kind"] != "model":
        if features is None:
            from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig, compile_legacy

            legacy_batch = GEPASearchConfig(
                ("declared-train",),
                ("declared-selection",),
                reflection_minibatch_size=search["batches"]["reflection_size"],
                preservation_batch_size=search["batches"]["extra_size"],
                module_selector=search["batches"]["module_selector"],
                use_merge=search["batches"]["use_merge"],
                max_iterations=search["iterations"],
            )
            try:
                features, _ = compile_legacy(search["method"], legacy_batch)
            except (ValueError, TypeError) as exc:
                raise PipelineConfigError(f"Invalid legacy search: {exc}") from exc
        if features.sampling == "complete":
            raise PipelineConfigError("YAML workflow pipelines require ordered batch strategies")
        if search["scoring"]["repair_weight"] and not features.acceptance.output_checks:
            raise PipelineConfigError("Repair scoring requires strategies.acceptance.output_checks")
        if search["revision"]["strategy"] == "sequential-repair" and any(
            option.search.merge for option in features.options
        ):
            raise PipelineConfigError("sequential-repair requires use_merge=False")
        data["strategies"] = json.loads(json.dumps(asdict(features)))
    else:
        data["strategies"] = None
    search["kind"] = "model" if candidate["kind"] == "model" else "workflow"
    search.pop("method")
    if candidate["kind"] != "model":
        for key in ("extra_size", "module_selector", "use_merge"):
            search["batches"].pop(key)
    if "skill_bindings" in data:
        from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig
        from alphahebe.optimization.skills.bindings import compile_bindings

        if candidate["kind"] == "model" or search["controller_session_rollover"]:
            raise PipelineConfigError(
                "Phase skills require workflow search without static session rollover"
            )
        try:
            compile_bindings(
                data["skill_bindings"],
                features=features,
                revisions=RevisionSearchConfig(**search["revision"]),
                artifact_kind=candidate["kind"],
            )
        except (TypeError, ValueError) as exc:
            raise PipelineConfigError(str(exc)) from exc
    acceptance = _block(data.setdefault("acceptance", {}), "acceptance", {"promotion", "options"})
    acceptance.setdefault("promotion", "disabled")
    acceptance.setdefault("options", {})
    _choice(acceptance["promotion"], "acceptance.promotion", {"disabled", "independent"})
    if not isinstance(acceptance["options"], dict):
        raise PipelineConfigError("acceptance.options must be a mapping")
    return PipelineConfig(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")), base
    )


def load_pipeline_config(path):
    """Read one UTF-8 YAML recipe; paths belong to the recipe's parent directory."""
    source = Path(path).expanduser().absolute()
    try:
        data = yaml.load(source.read_text(encoding="utf-8"), Loader=_RecipeLoader)
    except yaml.YAMLError as exc:
        raise PipelineConfigError("Invalid pipeline YAML syntax") from exc
    return parse_pipeline_config(data, base_dir=source.parent)

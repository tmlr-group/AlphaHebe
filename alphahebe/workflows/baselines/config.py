"""Frozen baseline experiment specifications resolved from YAML plus CLI overrides.

One specification selects the harness, target model, improvement algorithm and
benchmark family of a single experiment arm. Credential values never enter a
specification: they are referenced by environment variable name and injected by
the evaluation envelope at execution time.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

from alphahebe._internal.json_file import digest
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.sft.selection import SFTSelection

SCHEMA = "alphahebe.baseline-experiment.v1"

HARNESSES = (
    "native_code",
    "pi",
    "deepseek_harness",
    "opencode",
    "terminus2",
    "terminus2_native",
    "mini_swe_agent",
)
ALGORITHMS = ("none", "sft", "grpo", "codapo", "gepa", "meta_harness")
BENCHMARKS = (
    "hle_verified",
    "ale_bench",
    "evox_problems",
    "frontier_cs",
    "sky_harbor",
    "terminal_bench2",
    "swe_bench",
)
MODEL_ALGORITHMS = ("sft", "grpo", "codapo")
TRAINING_HARNESS_OPTIONS = ("hebe_local_model", "hebe_opencode", "hebe_pi", "hebe_deepseek")

BENCHMARK_PLUGINS = {
    "hle_verified": "alphadiana.benchmarks.hle.verified",
    "ale_bench": "alphadiana.benchmarks.ale.ale_bench",
    "evox_problems": "alphadiana.benchmarks.skydiscover.problems",
    "frontier_cs": "alphadiana.benchmarks.skydiscover.frontier_cs",
    "sky_harbor": "alphadiana.benchmarks.harbor_single_file",
    "terminal_bench2": "alphadiana.benchmarks.terminal_bench2.benchmark",
    "swe_bench": "alphadiana.benchmarks.swe_bench.benchmark",
}

IMAGE_ENV = {
    "pi": "PI_HARNESS_IMAGE",
    "opencode": "OPENCODE_HARNESS_IMAGE",
    "deepseek_harness": "DEEPSEEK_HARNESS_IMAGE",
}

_TOP_LEVEL_KEYS = {
    "schema",
    "run_id",
    "harness",
    "model",
    "benchmark",
    "algorithm",
    "proposer",
    "training",
    "max_trials",
    "acceptance",
}
_HARNESS_KEYS = {"name", "version", "image", "image_env", "config", "source"}
_MODEL_KEYS = {"name", "api_base", "api_base_env", "api_key_env", "checkpoint_path"}
_BENCHMARK_KEYS = {
    "name",
    "config",
    "scorer_config",
    "ale_feedback",
    "timeout_seconds",
    "num_samples",
    "max_concurrent",
    "train_problem_ids",
    "heldout_problem_ids",
    "provenance_mode",
    "task_retries",
}
_ALGORITHM_KEYS = {"name", "optimizer"}
_PROPOSER_KEYS = {
    "model",
    "api_base",
    "api_base_env",
    "api_key_env",
    "max_tokens",
    "request_timeout_s",
    "timeout_seconds",
}
_TRAINING_KEYS = {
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
    "replay_rollout_routes",
    "max_new_tokens",
    "temperature",
    "seed",
    "group_size",
    "device",
    "selection",
    "codapo",
    "lora",
}
# Derived from SFTSelection itself: one authority for selection option keys.
_SELECTION_KEYS = {item.name for item in fields(SFTSelection)}
# Frozen per-arm inputs owned by the specification, not by harness.config.
_HARNESS_RESERVED_CONFIG_KEYS = frozenset({"image", "model", "api_base", "api_key"})
_SOURCE_KEYS = {"workspace", "entrypoint"}
_ACCEPTANCE_KEYS = {"promotion"}


class SpecificationError(ValueError):
    """A specification is incomplete, contradictory or unsupported."""


@dataclass(frozen=True, slots=True)
class HarnessSpec:
    name: str
    version: str = "model-deployment-v1"
    image: str | None = None
    image_env: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str | None = None
    api_base: str | None = None
    api_base_env: str | None = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    checkpoint_path: str | None = None


@dataclass(frozen=True, slots=True)
class ProposerSpec:
    model: str | None = None
    api_base: str | None = None
    api_base_env: str | None = "OPENAI_BASE_URL"
    # None means "unset"; the HLE judge channel falls back to the target model's
    # credential name, optimization proposers default to OPENAI_API_KEY.
    api_key_env: str | None = None
    max_tokens: int = 4096
    request_timeout_s: float = 300.0
    timeout_seconds: float = 600.0


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    scorer_config: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float | None = 7200.0
    num_samples: int = 1
    train_problem_ids: tuple[str, ...] = ()
    heldout_problem_ids: tuple[str, ...] = ()
    max_concurrent: int = 1
    ale_feedback: dict[str, int] | None = None
    provenance_mode: str = "verified"
    task_retries: int = 0


@dataclass(frozen=True, slots=True)
class AlgorithmSpec:
    name: str
    optimizer: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TrainingSpec:
    python: str | None = None
    gpu: str = "0"
    harness: str = "hebe_local_model"
    harness_config: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 86400.0
    library_path: str | None = None
    allocator_strategy: str = "default"
    distributed: dict[str, Any] | None = None
    total_steps: int = 2
    learning_rate: float = 1e-6
    micro_batch_size: int = 8
    max_prompt_tokens: int = 16384
    max_rollout_logprob_error: float = 0.05
    replay_rollout_routes: bool = False
    max_new_tokens: int = 8192
    temperature: float = 1.0
    seed: int = 23
    group_size: int = 8
    device: str = "cuda"
    selection: dict[str, Any] | None = None
    lora: tuple[int, int] | None = None
    codapo: CoDaPOConfig | None = None


@dataclass(frozen=True, slots=True)
class AcceptanceSpec:
    """Controls whether an arm may enter protected promotion evaluation."""

    promotion: str = "enabled"


@dataclass(frozen=True, slots=True)
class BaselineSpec:
    harness: HarnessSpec
    model: ModelSpec
    benchmark: BenchmarkSpec
    algorithm: AlgorithmSpec
    proposer: ProposerSpec | None = None
    training: TrainingSpec | None = None
    max_trials: int = 4
    run_id: str | None = None
    acceptance: AcceptanceSpec = field(default_factory=AcceptanceSpec)

    @property
    def default_run_id(self) -> str:
        return "-".join(
            part
            for part in (
                self.harness.name,
                _model_tag(self.model.name),
                self.algorithm.name.replace("meta_harness", "meta"),
                _benchmark_tag(self.benchmark.name),
            )
            if part
        )

    def resolved(self) -> dict:
        value = asdict(self)
        if self.acceptance.promotion == "enabled":
            # Keep the historical resolved shape and digest for ordinary arms.
            value.pop("acceptance")
        if self.benchmark.max_concurrent == 1:
            # Historical envelopes already default to one worker; preserve
            # their configuration/resume identity when no new control is used.
            del value["benchmark"]["max_concurrent"]
        if self.benchmark.provenance_mode == "verified":
            del value["benchmark"]["provenance_mode"]
        if self.benchmark.task_retries == 0:
            del value["benchmark"]["task_retries"]
        if self.training is not None and self.training.codapo is None:
            del value["training"]["codapo"]
        if self.training is not None and self.training.distributed is None:
            del value["training"]["distributed"]
        return value


def _benchmark_tag(name: str) -> str:
    return {
        "hle_verified": "hle",
        "ale_bench": "ale",
        "evox_problems": "evox",
        "frontier_cs": "frontier_cs",
        "sky_harbor": "sky_harbor",
        "terminal_bench2": "tb2",
        "swe_bench": "swe",
    }[name]


def _model_tag(name: str | None) -> str:
    if not name:
        return "model"
    tag = re.sub(r"[^a-z0-9]+", "-", name.rsplit("/", 1)[-1].lower()).strip("-")
    return tag or "model"


def _section(raw: dict, name: str, allowed: set[str]) -> dict:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise SpecificationError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise SpecificationError(
            f"Unknown {name} keys {sorted(map(repr, unknown))}; allowed keys: {sorted(allowed)}"
        )
    return dict(value)


def _mapping(value: object, label: str) -> dict:
    """Free-form passthrough payload validated by the owning integration."""
    if not isinstance(value, dict):
        raise SpecificationError(f"{label} must be a mapping")
    if any(not isinstance(key, str) or not key for key in value):
        raise SpecificationError(f"{label} keys must be non-empty strings")
    return dict(value)


def _optional_str(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(f"{label} must be a non-empty string or null")
    return value.strip()


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(f"{label} must be a non-empty string")
    return value.strip()


def _env_name(value: object, label: str) -> str:
    name = _identifier(value, label)
    if not name.isidentifier():
        raise SpecificationError(f"{label} must name an environment variable")
    return name


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise SpecificationError(f"{label} must be a positive integer")
    return value


def _nonnegative_int(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise SpecificationError(f"{label} must be a non-negative integer")
    return value


def _positive_float(value: object, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise SpecificationError(f"{label} must be positive and finite")
    return float(value)


def _resolve_path(value: object, base_dir: Path | None) -> object:
    if not isinstance(value, str) or not value or base_dir is None:
        return value
    path = Path(value)
    resolved = path if path.is_absolute() else base_dir / path
    try:
        if "\0" in str(resolved):
            raise ValueError("embedded NUL byte")
        # Absolutize without dereferencing symlinks: a configured interpreter
        # is typically a virtualenv's symlinked bin/python, and resolving it
        # to the base interpreter would discard the virtualenv's packages.
        return os.path.abspath(str(resolved))
    except (OSError, ValueError) as exc:
        raise SpecificationError(
            f"Path {value!r} cannot be resolved: {type(exc).__name__}"
        ) from exc


def _resolve_paths(config: dict, base_dir: str | Path | None) -> dict:
    """Resolve relative paths in place; absent keys stay absent (never null-injected)."""
    root = Path(base_dir).resolve() if base_dir is not None else None
    config = dict(config)

    def resolved(mapping: dict, key: str) -> dict:
        value = _resolve_path(mapping.get(key), root)
        return {**mapping, key: value} if isinstance(value, str) else mapping

    harness = dict(_section(config, "harness", _HARNESS_KEYS))
    if isinstance(harness.get("source"), dict) and isinstance(
        harness["source"].get("workspace"), str
    ):
        harness["source"] = resolved(dict(harness["source"]), "workspace")
    config["harness"] = harness
    config["model"] = resolved(dict(_section(config, "model", _MODEL_KEYS)), "checkpoint_path")
    if config.get("training") is not None:
        training = dict(_section(config, "training", _TRAINING_KEYS))
        for key in ("python", "library_path"):
            if isinstance(training.get(key), str):
                training = resolved(training, key)
        config["training"] = training
    benchmark = dict(_section(config, "benchmark", _BENCHMARK_KEYS))
    if isinstance(benchmark.get("config"), dict) and isinstance(
        benchmark["config"].get("repository_path"), str
    ):
        benchmark["config"] = resolved(dict(benchmark["config"]), "repository_path")
    config["benchmark"] = benchmark
    return config


def load_target(config: dict) -> tuple[HarnessSpec, ModelSpec]:
    """Parse the canonical target bindings shared by baseline and native envelopes."""
    harness_raw = _section(config, "harness", _HARNESS_KEYS)
    harness = HarnessSpec(
        name=_identifier(harness_raw.get("name"), "harness.name"),
        version=_identifier(harness_raw.get("version", "model-deployment-v1"), "harness.version"),
        image=_optional_str(harness_raw.get("image"), "harness.image"),
        image_env=_optional_str(harness_raw.get("image_env"), "harness.image_env"),
        config=_mapping(harness_raw.get("config", {}), "harness.config"),
        source=harness_raw.get("source"),
    )
    if harness.name not in HARNESSES:
        raise SpecificationError(
            f"harness.name {harness.name!r} is unsupported; choose one of {list(HARNESSES)}"
        )
    if harness.image_env is not None and not harness.image_env.isidentifier():
        raise SpecificationError("harness.image_env must name an environment variable")
    if "image" in harness_raw and "image_env" in harness_raw:
        raise SpecificationError("harness declares both image and image_env; keep exactly one")
    if harness.image_env in IMAGE_ENV.values() and harness.image_env != IMAGE_ENV.get(harness.name):
        raise SpecificationError(
            f"harness.image_env {harness.image_env!r} belongs to the other harness; "
            f"use {IMAGE_ENV.get(harness.name)!r} or a custom variable name"
        )
    reserved = _HARNESS_RESERVED_CONFIG_KEYS & set(harness.config)
    if reserved:
        raise SpecificationError(
            f"harness.config must not override frozen inputs {sorted(reserved)}; "
            "set them through harness.image, model.name and model.api_base"
        )
    if harness.config.get("runtime") == "process" and (harness.image or harness.image_env):
        raise SpecificationError("process runtime excludes image/image_env")
    if harness.source is not None:
        if not isinstance(harness.source, dict):
            raise SpecificationError("harness.source must be a mapping")
        unknown = set(harness.source) - _SOURCE_KEYS
        if unknown:
            raise SpecificationError(
                f"Unknown harness.source keys {sorted(map(repr, unknown))}; allowed: "
                f"{sorted(_SOURCE_KEYS)} (the revision is pinned from the workspace's "
                "own git history)"
            )

    model_raw = _section(config, "model", _MODEL_KEYS)
    if "api_base" in model_raw and "api_base_env" in model_raw:
        raise SpecificationError("model declares both api_base and api_base_env; keep exactly one")
    model = ModelSpec(
        name=_optional_str(model_raw.get("name"), "model.name"),
        api_base=_optional_str(model_raw.get("api_base"), "model.api_base"),
        api_base_env=_optional_str(
            model_raw.get("api_base_env", "OPENAI_BASE_URL"), "model.api_base_env"
        ),
        api_key_env=_env_name(model_raw.get("api_key_env", "OPENAI_API_KEY"), "model.api_key_env"),
        checkpoint_path=_optional_str(model_raw.get("checkpoint_path"), "model.checkpoint_path"),
    )

    return harness, model


def load_spec(config: dict, *, base_dir: str | Path | None = None) -> BaselineSpec:
    """Parse and validate one experiment specification; fail before any execution.

    Relative harness.source.workspace, model.checkpoint_path, training.python and
    evox repository_path values resolve against ``base_dir`` (the configuration
    file's directory) to absolute paths that keep symlinks intact. Unknown
    structural keys are rejected so a frozen specification can never run with
    silently substituted defaults.
    """
    if not isinstance(config, dict):
        raise SpecificationError("Specification must be a mapping")
    schema = config.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise SpecificationError(f"Unsupported specification schema {schema!r}")
    unknown = set(config) - _TOP_LEVEL_KEYS
    if unknown:
        raise SpecificationError(
            f"Unknown top-level keys {sorted(map(repr, unknown))}; "
            f"allowed: {sorted(_TOP_LEVEL_KEYS)}"
        )
    config = _resolve_paths(config, base_dir)

    harness, model = load_target(config)
    harness_raw = config.get("harness", {})
    model_raw = config.get("model", {})

    acceptance_raw = _section(config, "acceptance", _ACCEPTANCE_KEYS)
    promotion_mode = acceptance_raw.get("promotion", "enabled")
    if promotion_mode not in {"enabled", "disabled"}:
        raise SpecificationError("acceptance.promotion must be enabled or disabled")
    acceptance = AcceptanceSpec(promotion=promotion_mode)

    benchmark_raw = _section(config, "benchmark", _BENCHMARK_KEYS)
    split_fields = {}
    for name in ("train_problem_ids", "heldout_problem_ids"):
        value = benchmark_raw.get(name, ()) or ()
        if not isinstance(value, (list, tuple)):
            raise SpecificationError(
                f"benchmark.{name} must be a list of problem ids, not {type(value).__name__}"
            )
        split_fields[name] = tuple(_identifier(item, f"benchmark.{name} entry") for item in value)
    train_ids = split_fields["train_problem_ids"]
    heldout_ids = split_fields["heldout_problem_ids"]
    benchmark = BenchmarkSpec(
        name=_identifier(benchmark_raw.get("name"), "benchmark.name"),
        config=_mapping(benchmark_raw.get("config", {}), "benchmark.config"),
        scorer_config=_mapping(benchmark_raw.get("scorer_config", {}), "benchmark.scorer_config"),
        ale_feedback=benchmark_raw.get("ale_feedback"),
        timeout_seconds=None
        if benchmark_raw.get("timeout_seconds", 7200) is None
        else _positive_float(
            benchmark_raw.get("timeout_seconds", 7200), "benchmark.timeout_seconds"
        ),
        num_samples=_positive_int(benchmark_raw.get("num_samples", 1), "benchmark.num_samples"),
        max_concurrent=_positive_int(
            benchmark_raw.get("max_concurrent", 1), "benchmark.max_concurrent"
        ),
        train_problem_ids=train_ids,
        heldout_problem_ids=heldout_ids,
        provenance_mode=benchmark_raw.get("provenance_mode", "verified"),
        task_retries=_nonnegative_int(
            benchmark_raw.get("task_retries", 0),
            "benchmark.task_retries",
        ),
    )
    if benchmark.provenance_mode not in {"verified", "source_snapshot"}:
        raise SpecificationError("benchmark.provenance_mode must be verified or source_snapshot")
    if benchmark.name not in BENCHMARKS:
        raise SpecificationError(
            f"benchmark.name {benchmark.name!r} is unsupported; choose one of {list(BENCHMARKS)}"
        )
    if benchmark.ale_feedback is not None:
        if (
            not isinstance(benchmark.ale_feedback, dict)
            or set(benchmark.ale_feedback) != {"rounds", "parallel_judges"}
            or type(benchmark.ale_feedback["rounds"]) is not int
            or benchmark.ale_feedback["rounds"] < 1
            or type(benchmark.ale_feedback["parallel_judges"]) is not int
            or benchmark.ale_feedback["parallel_judges"] < 1
            or acceptance.promotion != "disabled"
            or benchmark.num_samples != 1
            or benchmark.config.get("lite_version") is not False
        ):
            raise SpecificationError(
                "ALE revision search requires positive sequential full-split rounds"
            )
    _validate_benchmark_config(benchmark)

    algorithm_raw = _section(config, "algorithm", _ALGORITHM_KEYS)
    algorithm = AlgorithmSpec(
        name=_identifier(algorithm_raw.get("name"), "algorithm.name"),
        optimizer=_mapping(algorithm_raw.get("optimizer", {}), "algorithm.optimizer"),
    )
    if algorithm.name not in ALGORITHMS:
        raise SpecificationError(
            f"algorithm.name {algorithm.name!r} is unsupported; choose one of {list(ALGORITHMS)}"
        )

    proposer = None
    if config.get("proposer") is not None:
        proposer_raw = _section(config, "proposer", _PROPOSER_KEYS)
        if "api_base" in proposer_raw and "api_base_env" in proposer_raw:
            raise SpecificationError(
                "proposer declares both api_base and api_base_env; keep exactly one"
            )
        proposer = ProposerSpec(
            model=_optional_str(proposer_raw.get("model"), "proposer.model"),
            api_base=_optional_str(proposer_raw.get("api_base"), "proposer.api_base"),
            api_base_env=_optional_str(
                proposer_raw.get("api_base_env", "OPENAI_BASE_URL"), "proposer.api_base_env"
            ),
            api_key_env=_optional_str(proposer_raw.get("api_key_env"), "proposer.api_key_env"),
            max_tokens=_positive_int(proposer_raw.get("max_tokens", 4096), "proposer.max_tokens"),
            request_timeout_s=_positive_float(
                proposer_raw.get("request_timeout_s", 300), "proposer.request_timeout_s"
            ),
            timeout_seconds=_positive_float(
                proposer_raw.get("timeout_seconds", 600), "proposer.timeout_seconds"
            ),
        )
        if proposer.api_base_env is not None and not proposer.api_base_env.isidentifier():
            raise SpecificationError("proposer.api_base_env must name an environment variable")
        if proposer.api_key_env is not None and not proposer.api_key_env.isidentifier():
            raise SpecificationError("proposer.api_key_env must name an environment variable")

    training = None
    if config.get("training") is not None:
        training_raw = _section(config, "training", _TRAINING_KEYS)
        selection = training_raw.get("selection")
        if selection is not None and not isinstance(selection, dict):
            raise SpecificationError("training.selection must be a mapping")
        if selection is not None:
            unknown = set(selection) - _SELECTION_KEYS
            if unknown:
                raise SpecificationError(
                    f"Unknown training.selection keys {sorted(map(repr, unknown))}; "
                    f"allowed: {sorted(_SELECTION_KEYS)}"
                )
        lora_raw = training_raw.get("lora")
        if lora_raw is None:
            lora = None
        elif (
            not isinstance(lora_raw, dict)
            or set(lora_raw) != {"rank", "alpha"}
            or any(type(lora_raw[key]) is not int or lora_raw[key] < 1 for key in lora_raw)
        ):
            raise SpecificationError("training.lora must map rank and alpha to positive integers")
        else:
            lora = (lora_raw["rank"], lora_raw["alpha"])
        allocator_strategy = training_raw.get("allocator_strategy", "default")
        replay_routes = training_raw.get("replay_rollout_routes", False)
        if type(replay_routes) is not bool:
            raise SpecificationError("training.replay_rollout_routes must be boolean")
        if type(allocator_strategy) is not str or allocator_strategy not in {
            "default",
            "expandable_segments",
        }:
            raise SpecificationError(
                "training.allocator_strategy must be default or expandable_segments"
            )
        codapo = training_raw.get("codapo")
        if codapo is not None:
            try:
                codapo = CoDaPOConfig(**_mapping(codapo, "training.codapo"))
            except (TypeError, ValueError) as exc:
                raise SpecificationError(f"training.codapo is invalid: {exc}") from exc
        distributed = training_raw.get("distributed")
        if distributed is not None:
            from alphahebe.backends.verl.runtime.distributed import DistributedTraining

            try:
                distributed = DistributedTraining.from_dict(distributed).to_dict()
            except (TypeError, ValueError) as exc:
                raise SpecificationError(f"training.distributed is invalid: {exc}") from exc
        training = TrainingSpec(
            distributed=distributed,
            python=_optional_str(training_raw.get("python"), "training.python"),
            gpu=_identifier(training_raw.get("gpu", "0"), "training.gpu"),
            harness=_identifier(
                training_raw.get("harness", "hebe_local_model"), "training.harness"
            ),
            harness_config=_mapping(
                training_raw.get("harness_config", {}), "training.harness_config"
            ),
            timeout_seconds=_positive_float(
                training_raw.get("timeout_seconds", 86400), "training.timeout_seconds"
            ),
            library_path=_optional_str(training_raw.get("library_path"), "training.library_path"),
            allocator_strategy=allocator_strategy,
            replay_rollout_routes=replay_routes,
            max_rollout_logprob_error=_positive_float(
                training_raw.get("max_rollout_logprob_error", 0.05),
                "training.max_rollout_logprob_error",
            ),
            total_steps=_positive_int(training_raw.get("total_steps", 2), "training.total_steps"),
            learning_rate=_positive_float(
                training_raw.get("learning_rate", 1e-6), "training.learning_rate"
            ),
            micro_batch_size=_positive_int(
                training_raw.get("micro_batch_size", 8), "training.micro_batch_size"
            ),
            max_prompt_tokens=_positive_int(
                training_raw.get("max_prompt_tokens", 16384), "training.max_prompt_tokens"
            ),
            max_new_tokens=_positive_int(
                training_raw.get("max_new_tokens", 8192), "training.max_new_tokens"
            ),
            temperature=_positive_float(
                training_raw.get("temperature", 1.0), "training.temperature"
            ),
            seed=_nonnegative_int(training_raw.get("seed", 23), "training.seed"),
            group_size=_positive_int(training_raw.get("group_size", 8), "training.group_size"),
            device=_identifier(training_raw.get("device", "cuda"), "training.device"),
            selection=None if selection is None else dict(selection),
            lora=lora,
            codapo=codapo,
        )
        if training.device not in {"cpu", "cuda"}:
            raise SpecificationError("training.device must be cpu or cuda")
        if not re.fullmatch(r"[0-9]+(,[0-9]+)*", training.gpu) or len(
            set(training.gpu.split(","))
        ) != len(training.gpu.split(",")):
            raise SpecificationError("training.gpu must be unique physical GPU indices")

    model_arm = algorithm.name in MODEL_ALGORITHMS
    optimization_arm = algorithm.name in ("gepa", "meta_harness")
    if not model_arm and "training" in config:
        raise SpecificationError("training applies to sft, grpo and codapo model arms")
    if not model_arm and any(
        name in benchmark_raw for name in ("train_problem_ids", "heldout_problem_ids")
    ):
        raise SpecificationError(
            "benchmark train/held-out problem ids apply to model training arms; "
            "harness arms evaluate the full frozen inventory"
        )
    if not model_arm and "checkpoint_path" in model_raw:
        raise SpecificationError(
            "model.checkpoint_path applies to model training arms; harness arms sample the "
            "deployed endpoint model"
        )
    if model_arm:
        dead_harness = [key for key in ("image", "image_env", "version") if key in harness_raw]
        if harness_raw.get("config"):
            dead_harness.append("config")
        if dead_harness:
            raise SpecificationError(
                f"harness {sorted(dead_harness)} are not read by model training arms; "
                "sampling and evaluation run from the local checkpoint (its "
                "settings belong in training.harness_config)"
            )
        dead_model = [
            key for key in ("api_base", "api_base_env", "api_key_env") if key in model_raw
        ]
        if dead_model:
            raise SpecificationError(
                f"model {sorted(dead_model)} are not read by model training arms; the "
                "checkpoint and trainer environment own the model endpoint"
            )
    if not optimization_arm and "max_trials" in config:
        raise SpecificationError(
            "max_trials applies to gepa and meta_harness only; this arm would silently ignore it"
        )
    if algorithm.name != "sft" and "selection" in (config.get("training") or {}):
        raise SpecificationError(
            "training.selection applies to sft only; no other arm filters its data"
        )
    if algorithm.name != "meta_harness" and "source" in harness_raw:
        raise SpecificationError(
            "harness.source applies to meta_harness only; remove it from this arm"
        )
    if acceptance.promotion == "disabled":
        local_development = (
            algorithm.name == "none" and benchmark.provenance_mode == "source_snapshot"
        )
        if algorithm.name != "meta_harness" and not local_development:
            raise SpecificationError(
                "acceptance.promotion=disabled requires meta_harness or a Fixed "
                "source-snapshot baseline"
            )
        if algorithm.name == "meta_harness" and (
            benchmark.name != "ale_bench" or harness.name != "pi"
        ):
            raise SpecificationError(
                "public-only acceptance requires the Pi meta_harness on ALE-Bench"
            )
    if proposer is not None:
        proposer_only_keys = set(proposer_raw)
        if algorithm.name in ("gepa", "meta_harness"):
            unread = (
                {"timeout_seconds"}
                if algorithm.name == "gepa"
                else {"max_tokens", "request_timeout_s"}
            )
            options = algorithm.optimizer.get("proposer", {})
            if (
                algorithm.name == "meta_harness"
                and isinstance(options, dict)
                and options.get("kind") == "structured_chat"
            ):
                unread = set()
            if (
                algorithm.name == "meta_harness"
                and isinstance(options, dict)
                and options.get("kind") == "pi"
            ):
                # Pi receives an explicit complete runtime, not Codex connection defaults.
                unread = proposer_only_keys - {"model"}
            ignored = proposer_only_keys & unread
            if ignored:
                raise SpecificationError(
                    f"proposer keys {sorted(map(repr, ignored))} are not read by "
                    f"{algorithm.name!r}; remove them (each method composes only the "
                    "connection fields its optimizer model consumes)"
                )
        elif benchmark.name == "hle_verified":
            unknown = proposer_only_keys - {"api_key_env"}
            if unknown:
                raise SpecificationError(
                    f"proposer keys {sorted(map(repr, unknown))} are not read by an "
                    "HLE-Verified audit; the judge model and endpoint come from "
                    "benchmark.scorer_config (judge_model/api_base) and only the "
                    "credential reference is taken from proposer"
                )
        else:
            raise SpecificationError(
                "proposer applies to gepa/meta_harness optimization and the HLE "
                "judge credential; this arm would silently ignore it"
            )
    spec = BaselineSpec(
        harness=harness,
        model=model,
        benchmark=benchmark,
        algorithm=algorithm,
        proposer=proposer,
        training=training,
        max_trials=_positive_int(config.get("max_trials", 4), "max_trials"),
        run_id=config.get("run_id"),
        acceptance=acceptance,
    )
    if spec.run_id is not None:
        spec = replace(spec, run_id=_identifier(spec.run_id, "run_id"))
    spec = _validate_capabilities(spec)
    try:
        json.dumps(spec.resolved(), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise SpecificationError(
            f"specification is not canonically serializable: {type(exc).__name__}: {exc}"
        ) from exc
    return spec


def _inspected(predicate, path: str, label: str) -> bool:
    """Existence probes fail as SpecificationError, not raw OSError."""
    try:
        return predicate(Path(path))
    except OSError as exc:
        raise SpecificationError(f"{label} cannot be inspected: {type(exc).__name__}") from exc


def _validate_benchmark_config(benchmark: BenchmarkSpec) -> None:
    config = benchmark.config
    if "num_samples" in config:
        # Nothing consumes benchmark.config.num_samples; sampling breadth is
        # governed by the structured benchmark.num_samples field that reaches
        # the envelope. Accepting a dead copy here would let a divergent value
        # silently misreport or crash coverage derivation after paid runs.
        raise SpecificationError(
            "benchmark.config.num_samples is not consumed; set the structured "
            "benchmark.num_samples field instead"
        )
    if benchmark.name == "evox_problems":
        if "max_tasks" in config:
            # The EvoX plugin never reads a task cap; the frozen problems list
            # is the complete inventory. Accepting the key would imply a limit
            # that does not exist.
            raise SpecificationError(
                "evox_problems does not consume benchmark.config.max_tasks; "
                "the frozen problems list is the complete inventory"
            )
        repository = _optional_str(config.get("repository_path"), "repository_path")
        if repository is None or not _inspected(Path.is_dir, repository, "repository_path"):
            raise SpecificationError(
                "evox_problems requires repository_path pointing at the pinned "
                "SkyDiscover checkout directory"
            )
        revision = config.get("revision")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise SpecificationError("evox_problems requires a 40-hex revision")
        problems = config.get("problems", [])
        if not isinstance(problems, list) or not problems:
            raise SpecificationError("evox_problems requires a non-empty problems list")
        seen: set[str] = set()
        for item in problems:
            if not isinstance(item, dict):
                raise SpecificationError("each evox problem must be a mapping")
            problem_id = _identifier(item.get("id"), "evox problem id")
            _identifier(item.get("path"), f"evox problem {problem_id} path")
            if item.get("mode") is not None and item.get("mode") not in {"train", "test"}:
                raise SpecificationError(f"evox problem {problem_id} has an unknown mode")
            if problem_id in seen:
                raise SpecificationError(f"duplicate evox problem id {problem_id!r}")
            seen.add(problem_id)
    elif benchmark.name == "sky_harbor":
        tasks = config.get("tasks")
        if (
            not isinstance(tasks, list)
            or not tasks
            or any(
                not isinstance(task, dict)
                or not isinstance(task.get("id"), str)
                or not task["id"].strip()
                for task in tasks
            )
            or len({task["id"] for task in tasks}) != len(tasks)
        ):
            raise SpecificationError("sky_harbor requires a frozen list of distinct task IDs")
    elif benchmark.name == "frontier_cs":
        ids = config.get("problem_ids")
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(task_id) is not int or task_id < 0 for task_id in ids)
            or len(ids) != len(set(ids))
        ):
            raise SpecificationError("frontier_cs requires a frozen list of distinct numeric IDs")
    elif benchmark.name == "ale_bench":
        ids = config.get("problem_ids")
        if not isinstance(ids, (str, list, tuple)) or not len(ids):
            raise SpecificationError(
                "ale_bench requires a frozen problem_ids inventory (a list of ids or a "
                "comma-separated string); the full benchmark catalog is not a valid split"
            )
        parts = (
            [part.strip() for part in ids.split(",") if part.strip()]
            if isinstance(ids, str)
            else list(ids)
        )
        seen: set[str] = set()
        normalized: list[str] = []
        for item in parts:
            problem_id = _identifier(item, "ale_bench problem_ids entry")
            if problem_id in seen:
                raise SpecificationError(f"duplicate ale_bench problem id {problem_id!r}")
            seen.add(problem_id)
            normalized.append(problem_id)
        if not normalized:
            raise SpecificationError("ale_bench problem_ids must name at least one problem")
        # Normalize once so the stored inventory, deduplication and the
        # task-id mapping all see identical values.
        config["problem_ids"] = normalized


def _validate_capabilities(spec: BaselineSpec) -> BaselineSpec:
    algorithm = spec.algorithm.name
    benchmark = spec.benchmark.name
    if spec.algorithm.optimizer and algorithm not in ("gepa", "meta_harness"):
        raise SpecificationError(
            f"algorithm.optimizer applies to gepa and meta_harness only; this "
            f"{algorithm!r} arm would silently ignore it"
        )
    if benchmark in {"frontier_cs", "sky_harbor"} and algorithm != "none":
        raise SpecificationError(f"{benchmark} optimization requires explicit disjoint envelopes")
    if benchmark == "hle_verified" and algorithm != "none":
        raise SpecificationError(
            "HLE-Verified keeps its protected final-audit role: only algorithm 'none' "
            "may evaluate it. Optimization and training arms need an explicitly "
            "approved development split; do not feed final-test evidence into search."
        )
    if algorithm in MODEL_ALGORITHMS:
        _validate_model_arm(spec)
    else:
        _validate_harness_arm(spec)
    return spec


# For the methods supported by experiments, keep these option keys aligned
# with alphahebe.integrations.diana.optimization.optimize.OPTIMIZER_OPTION_FIELDS.
_OPTIMIZER_KEYS = {
    "gepa": {"steps", "budget", "engine", "reflection", "diagnosis", "feedback"},
    "meta_harness": {"iterations", "objective", "proposer", "diagnosis"},
}


def _validate_harness_arm(spec: BaselineSpec) -> None:
    model = spec.model
    if not model.name:
        raise SpecificationError(
            "harness arms require model.name (the target model name at the endpoint)"
        )
    if not model.api_base and not model.api_base_env:
        raise SpecificationError("harness arms require model.api_base or model.api_base_env")
    if spec.algorithm.name == "meta_harness":
        source = spec.harness.source
        if not source:
            raise SpecificationError(
                "meta_harness requires harness.source with workspace and entrypoint"
            )
        workspace = _optional_str(source.get("workspace"), "harness.source.workspace")
        entrypoint = _identifier(source.get("entrypoint"), "harness.source.entrypoint")
        if workspace is None or not _inspected(Path.is_dir, workspace, "harness.source.workspace"):
            raise SpecificationError(f"harness.source.workspace {workspace!r} is not a directory")
        if not _inspected(
            Path.is_file, str(Path(workspace) / entrypoint), "harness.source entrypoint"
        ):
            raise SpecificationError(f"harness.source entrypoint {entrypoint!r} is missing")
        unknown = set(spec.algorithm.optimizer) - _OPTIMIZER_KEYS["meta_harness"]
        if unknown:
            raise SpecificationError(
                f"meta_harness optimizer keys {sorted(map(repr, unknown))} are not "
                f"supported; allowed: {sorted(_OPTIMIZER_KEYS['meta_harness'])}"
            )
        if not spec.algorithm.optimizer.get("objective"):
            raise SpecificationError("meta_harness requires algorithm.optimizer.objective")
        if "iterations" in spec.algorithm.optimizer and (
            type(spec.algorithm.optimizer["iterations"]) is not int
            or spec.algorithm.optimizer["iterations"] < 1
        ):
            raise SpecificationError("meta_harness optimizer iterations must be a positive integer")
    import inspect

    from alphahebe.integrations.pi.proposer import PiCodeProposer
    from alphahebe.integrations.providers.codex import CodexProposer
    from alphahebe.integrations.providers.codex_remote import RemoteCodexProposer
    from alphahebe.integrations.providers.openai import OpenAIMessageLLM
    from alphahebe.integrations.providers.structured_chat import StructuredChatCodeProposer

    proposal_options = spec.algorithm.optimizer.get("proposer", {})
    provider = (
        proposal_options.get("kind", "codex") if isinstance(proposal_options, dict) else "codex"
    )
    providers = {
        "codex": CodexProposer,
        "codex_remote": RemoteCodexProposer,
        "structured_chat": StructuredChatCodeProposer,
        "pi": PiCodeProposer,
    }
    if not isinstance(provider, str) or provider not in providers:
        raise SpecificationError(
            "optimizer.proposer.kind must be codex, codex_remote, structured_chat or pi"
        )
    if (
        provider == "structured_chat"
        and "enable_thinking" in proposal_options
        and type(proposal_options["enable_thinking"]) is not bool
    ):
        raise SpecificationError("optimizer.proposer.enable_thinking must be a boolean")
    proposer_class = providers[provider]
    if provider == "pi":
        from alphahebe.integrations.pi.session import PiOptimizerConfig

        runtime = proposal_options.get("runtime")
        if not isinstance(runtime, dict):
            raise SpecificationError("optimizer.proposer.runtime must be a mapping")
        try:
            pi_config = PiOptimizerConfig(**runtime)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(f"Invalid Pi proposer runtime: {exc}") from exc
        if pi_config.model != spec.proposer.model:
            raise SpecificationError("proposer.model must match optimizer.proposer.runtime.model")
        retries = proposal_options.get("delivery_retries", 1)
        if (
            pi_config.max_model_calls is None
            or pi_config.max_model_calls > 20
            or type(retries) is not int
            or not 0 <= retries < pi_config.max_model_calls
        ):
            raise SpecificationError(
                "Pi delivery_retries requires 0 <= retries < max_model_calls <=20"
            )
    override_fields = {
        "reflection": {
            name for name in inspect.signature(OpenAIMessageLLM).parameters if name != "client"
        },
        # auth_file (an existing Codex ChatGPT login, read-only) is allowed as
        # a proposer override; when present the runner drops the explicit
        # endpoint pair so CodexProposer's exclusivity check passes.
        "proposer": {
            name
            for name in inspect.signature(proposer_class).parameters
            if name not in {"workspace", "client"}
        }
        | {"kind"},
    }
    for option, allowed_fields in override_fields.items():
        if option not in spec.algorithm.optimizer:
            continue
        override = spec.algorithm.optimizer[option]
        if not isinstance(override, dict):
            raise SpecificationError(
                f"algorithm.optimizer.{option} must be a mapping of connection overrides"
            )
        unknown = set(override) - allowed_fields
        if unknown:
            raise SpecificationError(
                f"algorithm.optimizer.{option} keys {sorted(map(repr, unknown))} "
                f"are not supported; allowed: {sorted(allowed_fields)}"
            )
        unset = sorted(key for key, value in override.items() if value is None)
        if unset:
            raise SpecificationError(
                f"algorithm.optimizer.{option} keys {unset} must not be null; "
                "remove keys you do not want to override"
            )
    if "budget" in spec.algorithm.optimizer:
        from alphahebe.optimization.lifecycle.budget import ComputeBudget

        budget = spec.algorithm.optimizer["budget"]
        if not isinstance(budget, dict):
            raise SpecificationError("algorithm.optimizer.budget must be a mapping")
        allowed_budget = set(ComputeBudget.__dataclass_fields__)
        unknown = set(budget) - allowed_budget
        if unknown:
            raise SpecificationError(
                f"algorithm.optimizer.budget keys {sorted(map(repr, unknown))} are not supported; "
                f"allowed: {sorted(allowed_budget)}"
            )
    if spec.algorithm.name == "gepa":
        unknown = set(spec.algorithm.optimizer) - _OPTIMIZER_KEYS["gepa"]
        if unknown:
            raise SpecificationError(
                f"gepa optimizer keys {sorted(map(repr, unknown))} are not "
                f"supported; allowed: {sorted(_OPTIMIZER_KEYS['gepa'])}"
            )
        if "steps" in spec.algorithm.optimizer and (
            type(spec.algorithm.optimizer["steps"]) is not int
            or spec.algorithm.optimizer["steps"] < 0
        ):
            raise SpecificationError("gepa optimizer steps must be a non-negative integer")
        if "engine" in spec.algorithm.optimizer and not isinstance(
            spec.algorithm.optimizer["engine"], dict
        ):
            raise SpecificationError("gepa optimizer engine must be a mapping of engine options")
        if spec.algorithm.optimizer.get("feedback", "traces") not in ("traces", "score_only"):
            raise SpecificationError("gepa optimizer feedback must be traces or score_only")
    if spec.algorithm.name in ("gepa", "meta_harness"):
        if spec.proposer is None:
            raise SpecificationError(
                f"{spec.algorithm.name} requires a proposer model configured separately "
                "from the target model"
            )
        if not spec.proposer.model:
            raise SpecificationError(
                f"{spec.algorithm.name} requires proposer.model (the optimizer/proposer model name)"
            )


def _validate_model_arm(spec: BaselineSpec) -> None:
    model = spec.model
    if not model.checkpoint_path:
        raise SpecificationError(
            f"{spec.algorithm.name} requires model.checkpoint_path pointing at the local "
            "full Hugging Face safetensors checkpoint of the frozen baseline model"
        )
    if not _inspected(Path.is_dir, model.checkpoint_path, "model.checkpoint_path"):
        raise SpecificationError(
            f"model.checkpoint_path {model.checkpoint_path!r} is not a directory"
        )
    training = spec.training
    if training is None:
        raise SpecificationError(f"{spec.algorithm.name} requires a training section")
    total_gpus = len(training.gpu.split(","))
    if training.distributed is not None:
        from alphahebe.backends.verl.runtime.distributed import DistributedTraining

        try:
            cluster = DistributedTraining.from_dict(training.distributed)
            cluster.validate_algorithm(spec.algorithm.name)
            cluster.validate_path(model.checkpoint_path)
            if total_gpus != cluster.gpus_per_node:
                raise ValueError("training.gpu must match distributed gpus_per_node")
            total_gpus = cluster.world_size
        except (TypeError, ValueError) as exc:
            raise SpecificationError(f"training.distributed is invalid: {exc}") from exc
    if spec.harness.name == "deepseek_harness" and training.harness != "hebe_deepseek":
        raise SpecificationError(
            "DeepSeek model arms require training.harness=hebe_deepseek; "
            "generic or Pi sampling is not DeepSeek training"
        )
    if training.harness not in TRAINING_HARNESS_OPTIONS:
        raise SpecificationError(
            "training.harness must be a checkpoint-v1 capable evaluation harness "
            f"({list(TRAINING_HARNESS_OPTIONS)})"
        )
    if training.harness in {"hebe_pi", "hebe_deepseek"}:
        from alphahebe.integrations.diana._internal.native_config import checkpoint_settings

        expected = {"hebe_pi": "pi", "hebe_deepseek": "deepseek_harness"}[training.harness]
        if spec.harness.name != expected or training.device != "cuda":
            raise SpecificationError(
                f"{training.harness} requires harness.name={expected} and training.device=cuda"
            )
        try:
            settings = checkpoint_settings(training.harness_config)
        except (TypeError, ValueError, OSError) as exc:
            raise SpecificationError(f"training.harness_config is invalid: {exc}") from exc
        gpu_count = len(training.gpu.split(","))
        parallel_size = settings.get("tensor_parallel_size", 1)
        if parallel_size > gpu_count or (
            spec.algorithm.name != "sft" and gpu_count % parallel_size
        ):
            raise SpecificationError(
                "training.harness_config.tensor_parallel_size must fit the selected GPUs "
                "and divide their count for grpo"
            )
        context_window = settings.get("context_window", settings["max_model_len"])
        if training.max_new_tokens >= context_window:
            raise SpecificationError(
                "training.max_new_tokens must leave room for a Pi prompt in context_window"
            )
    if training.python is None or not _inspected(Path.is_file, training.python, "training.python"):
        raise SpecificationError(
            "training.python must point at the installed trainer-environment python "
            "executable; the API-only Hebe environment cannot train"
        )
    train_ids = spec.benchmark.train_problem_ids
    heldout_ids = spec.benchmark.heldout_problem_ids
    if not train_ids or not heldout_ids:
        raise SpecificationError(
            "model arms require benchmark.train_problem_ids and "
            "benchmark.heldout_problem_ids frozen before the run"
        )
    overlap = set(train_ids) & set(heldout_ids)
    if overlap:
        raise SpecificationError(
            f"training and held-out problems must be disjoint; shared: {sorted(overlap)}"
        )
    for label, id_list in (("train_problem_ids", train_ids), ("heldout_problem_ids", heldout_ids)):
        if len(set(id_list)) != len(id_list):
            raise SpecificationError(f"benchmark.{label} must not repeat a problem id")
    if spec.algorithm.name == "codapo":
        if training.codapo is None or training.total_steps % 2:
            raise SpecificationError("codapo requires training.codapo and an even total_steps")
    elif training.codapo is not None:
        raise SpecificationError("training.codapo requires the codapo algorithm")
    if spec.algorithm.name != "sft" and training.group_size < 2:
        raise SpecificationError("grpo requires training.group_size >= 2")
    if spec.algorithm.name != "sft" and (
        len(train_ids) * training.group_size % training.micro_batch_size
    ):
        raise SpecificationError(
            "grpo requires train problem count times group_size to divide into "
            "micro_batch_size batches"
        )
    if (
        spec.algorithm.name != "sft"
        and training.harness == "hebe_local_model"
        and len(train_ids) * training.group_size % (training.micro_batch_size * total_gpus)
    ):
        raise SpecificationError(
            "single-turn grpo samples must divide into global micro_batch_size batches "
            "across the selected GPUs"
        )
    if spec.algorithm.name == "sft" and training.selection is None:
        raise SpecificationError("sft requires training.selection with an explicit policy")
    if spec.algorithm.name == "sft":
        try:
            SFTSelection(**training.selection)
        except (TypeError, ValueError) as exc:
            raise SpecificationError(f"training.selection is invalid: {exc}") from exc
    inventory = _problem_inventory(spec)
    unknown = (set(train_ids) | set(heldout_ids)) - inventory
    if unknown:
        raise SpecificationError(
            "train/held-out problems are outside the frozen benchmark inventory: "
            f"{sorted(map(repr, unknown))}"
        )


def _problem_inventory(spec: BaselineSpec) -> set[str]:
    config = spec.benchmark.config
    if spec.benchmark.name == "evox_problems":
        return {problem["id"] for problem in config.get("problems", [])}
    # load_spec normalizes problem_ids to a list of stripped ids.
    return set(config.get("problem_ids") or ())


def _authority_problems(spec: BaselineSpec, authority: str) -> tuple[str, ...]:
    benchmark = spec.benchmark
    if spec.algorithm.name in MODEL_ALGORITHMS and authority == "training":
        return benchmark.train_problem_ids
    if spec.algorithm.name in MODEL_ALGORITHMS and authority == "promotion":
        return benchmark.heldout_problem_ids
    if benchmark.name in {"terminal_bench2", "swe_bench"}:
        return tuple(str(task_id) for task_id in benchmark.config.get("task_ids") or ())
    if benchmark.name == "evox_problems":
        return tuple(problem["id"] for problem in benchmark.config.get("problems", []))
    # load_spec normalizes problem_ids to a list of stripped ids.
    if benchmark.name == "sky_harbor":
        return tuple(task["id"] for task in benchmark.config["tasks"])
    return tuple(str(task_id) for task_id in benchmark.config.get("problem_ids") or ())


def task_ids(spec: BaselineSpec, authority: str) -> tuple[str, ...]:
    """Diana task IDs for one authority of the current benchmark family."""
    if spec.benchmark.name == "hle_verified":
        raise SpecificationError(
            "task_ids has no Diana task-id mapping for the protected HLE-Verified "
            "audit; its items are addressed by dataset identity, not problem ids"
        )
    prefix = {
        "ale_bench": "ale_bench_",
        "evox_problems": "evox_",
        "frontier_cs": "frontier_cs_",
        "sky_harbor": "sky_harbor_",
        "terminal_bench2": "tb2_",
        "swe_bench": "swe_",
    }[spec.benchmark.name]
    return tuple(
        f"{prefix}{problem.removeprefix(prefix)}"
        for problem in _authority_problems(spec, authority)
    )


def merge_cli(config: dict, overrides: dict) -> dict:
    """Apply CLI selections on top of the YAML configuration; CLI wins."""
    merged = dict(config)
    harness = dict(_section(merged, "harness", _HARNESS_KEYS))
    model = dict(_section(merged, "model", _MODEL_KEYS))
    benchmark = dict(_section(merged, "benchmark", _BENCHMARK_KEYS))
    algorithm = dict(_section(merged, "algorithm", _ALGORITHM_KEYS))
    if "harness" in overrides and overrides["harness"] is not None:
        harness["name"] = overrides["harness"]
    if "model" in overrides and overrides["model"] is not None:
        model["name"] = overrides["model"]
    if "benchmark" in overrides and overrides["benchmark"] is not None:
        benchmark["name"] = overrides["benchmark"]
    if "algorithm" in overrides and overrides["algorithm"] is not None:
        algorithm["name"] = overrides["algorithm"]
    merged["harness"], merged["model"] = harness, model
    merged["benchmark"], merged["algorithm"] = benchmark, algorithm
    return merged


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject repeated mapping keys instead of letting the last one win."""

    _MERGE = "tag:yaml.org,2002:merge"
    _VALUE = "tag:yaml.org,2002:value"
    _RESOLVED_BY_FLATTEN = {_MERGE, _VALUE}

    def __init__(self, stream):
        super().__init__(stream)
        # Flattening mutates mapping nodes and recurses into merge values.
        # Scan each node before flattening to distinguish explicit duplicates
        # from valid overrides when an anchor is reused.
        self._duplicate_scanned: set[int] = set()

    def construct_mapping(self, node, deep=False):
        self._reject_duplicate_keys(node, deep=deep)
        return super().construct_mapping(node, deep)

    def flatten_mapping(self, node):
        # Preserve merge precedence across PyYAML versions (yaml/pyyaml#953).
        # A previously flattened anchor can contain an inherited and an
        # explicit key with the same value. Keep the higher-precedence pair
        # when deduplicating repeated key-node references.
        local = []
        blocks = []
        for key, value in node.value:
            if key.tag == self._MERGE:
                if isinstance(value, yaml.SequenceNode):
                    blocks.extend(reversed(value.value))
                else:
                    blocks.append(value)
            else:
                if key.tag == self._VALUE:
                    key.tag = "tag:yaml.org,2002:str"
                local.append((key, value))
        node.value = local
        if not blocks:
            return
        inherited = {}
        for block in blocks:
            if not isinstance(block, yaml.MappingNode):
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"expected a mapping for merging, but found {block.id}",
                    block.start_mark,
                )
            self.flatten_mapping(block)
            for key, value in block.value:
                inherited.pop(key, None)
                inherited[key] = value
        node.value = [*inherited.items(), *local]

    def _reject_duplicate_keys(self, node, deep=False):
        if id(node) in self._duplicate_scanned:
            return
        self._duplicate_scanned.add(id(node))
        seen = set()
        for key_node, value_node in node.value:
            if key_node.tag in self._RESOLVED_BY_FLATTEN:
                # Merge (<<:) and value (=) keys are resolved by
                # flatten_mapping during the real construction;
                # flatten never calls construct_mapping on the merged block, so
                # scan its own keys here, with a per-block seen set (explicit
                # keys legally override merged ones and are not duplicates).
                if key_node.tag == self._MERGE:
                    blocks = (
                        value_node.value
                        if isinstance(value_node, yaml.SequenceNode)
                        else (value_node,)
                    )
                    for block in blocks:
                        if isinstance(block, yaml.MappingNode):
                            self._reject_duplicate_keys(block, deep=deep)
                continue
            key = self.construct_object(key_node, deep=deep)
            try:
                duplicate = key in seen
            except TypeError:
                continue
            if duplicate:
                raise SpecificationError(
                    f"Configuration repeats mapping key {key!r}; merge duplicate blocks "
                    "explicitly instead of relying on last-wins"
                )
            seen.add(key)


def read_yaml(path: str | Path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        # UnicodeDecodeError and embedded-NUL ValueErrors are not OSError
        # subclasses; they belong to the same unreadable-file failure class.
        raise SpecificationError(
            f"Configuration {str(path)!r} cannot be read: {type(exc).__name__}"
        ) from exc
    return parse_yaml(text, label=str(path))


def parse_yaml(text: str, *, label: str = "<stdin>") -> dict:
    """Parse file or stdin configuration with identical duplicate-key checks."""
    path = label
    try:
        document = yaml.load(text, Loader=_UniqueKeyLoader)
    except SpecificationError:
        raise
    except yaml.YAMLError as exc:
        raise SpecificationError(f"Configuration {str(path)!r} is not valid YAML: {exc}") from exc
    except RecursionError as exc:
        raise SpecificationError(
            f"Configuration {str(path)!r} is too deeply nested to parse"
        ) from exc
    except (TypeError, ValueError, KeyError, AttributeError, IndexError) as exc:
        raise SpecificationError(
            f"Configuration {str(path)!r} has an invalid explicit tag or value: {exc}"
        ) from exc
    if not isinstance(document, dict):
        raise SpecificationError(f"Configuration {str(path)!r} must be a YAML mapping")
    return document


def spec_digest(spec: BaselineSpec) -> str:
    return digest(spec.resolved())

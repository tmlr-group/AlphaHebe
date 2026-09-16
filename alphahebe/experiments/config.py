"""Frozen baseline experiment specifications resolved from YAML plus CLI overrides.

One specification selects the harness, target model, improvement algorithm and
benchmark family of a single experiment arm. Credential values never enter a
specification: they are referenced by environment variable name and injected by
the evaluation envelope at execution time.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from alphahebe._internal.json_file import digest

SCHEMA = "alphahebe.baseline-experiment.v1"

HARNESSES = ("pi", "deepseek_harness")
ALGORITHMS = ("none", "sft", "grpo", "gepa", "meta_harness")
BENCHMARKS = ("hle_verified", "ale_bench", "evox_problems")
MODEL_ALGORITHMS = ("sft", "grpo")
HARNESS_ALGORITHMS = ("none", "gepa", "meta_harness")

BENCHMARK_PLUGINS = {
    benchmark: f"alphahebe.integrations.diana.benchmarks.{benchmark}" for benchmark in BENCHMARKS
}

IMAGE_ENV = {
    "pi": "PI_HARNESS_IMAGE",
    "deepseek_harness": "DEEPSEEK_HARNESS_IMAGE",
}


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
    api_key_env: str | None = "OPENAI_API_KEY"
    max_tokens: int = 4096
    request_timeout_s: float = 300.0
    timeout_seconds: float = 600.0


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    scorer_config: dict[str, Any] = field(default_factory=dict)
    timeout_seconds: float = 7200.0
    num_samples: int = 1
    train_problem_ids: tuple[str, ...] = ()
    heldout_problem_ids: tuple[str, ...] = ()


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
    total_steps: int = 2
    learning_rate: float = 1e-6
    micro_batch_size: int = 8
    max_prompt_tokens: int = 16384
    max_new_tokens: int = 8192
    temperature: float = 1.0
    seed: int = 23
    group_size: int = 8
    device: str = "cuda"
    selection: dict[str, Any] | None = None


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

    @property
    def default_run_id(self) -> str:
        return "-".join(
            part
            for part in (
                self.harness.name,
                "qwen",
                self.algorithm.name,
                _benchmark_tag(self.benchmark.name),
            )
            if part
        )

    def resolved(self) -> dict:
        return asdict(self)


def _benchmark_tag(name: str) -> str:
    return {"hle_verified": "hle", "ale_bench": "ale", "evox_problems": "evox"}[name]


def _resolve_path(value: object, base_dir: Path | None) -> object:
    if not isinstance(value, str) or not value or base_dir is None:
        return value
    path = Path(value)
    return str(path.resolve()) if path.is_absolute() else str((base_dir / path).resolve())


def _resolve_paths(config: dict, base_dir: str | Path | None) -> dict:
    root = Path(base_dir).resolve() if base_dir is not None else None
    config = dict(config)
    harness = dict(_section(config, "harness"))
    if isinstance(harness.get("source"), dict):
        source = dict(harness["source"])
        source["workspace"] = _resolve_path(source.get("workspace"), root)
        harness["source"] = source
    config["harness"] = harness
    model = dict(_section(config, "model"))
    model["checkpoint_path"] = _resolve_path(model.get("checkpoint_path"), root)
    config["model"] = model
    if config.get("training") is not None:
        training = dict(_section(config, "training"))
        training["python"] = _resolve_path(training.get("python"), root)
        config["training"] = training
    return config


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise SpecificationError(f"{name} must be a mapping")
    return dict(value)


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SpecificationError(f"{label} must be a non-empty string")
    return value.strip()


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value < 1:
        raise SpecificationError(f"{label} must be a positive integer")
    return value


def _positive_float(value: object, label: str) -> float:
    if type(value) not in (int, float) or value <= 0:
        raise SpecificationError(f"{label} must be positive")
    return float(value)


def _env_name(value: object, label: str) -> str:
    name = _identifier(value, label)
    if not name.isidentifier():
        raise SpecificationError(f"{label} must name an environment variable")
    return name


def _resolve_env_value(value: object, env_name: object, label: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(env_name, str) and env_name.strip():
        resolved = os.environ.get(env_name.strip())
        if resolved and resolved.strip():
            return resolved.strip()
        raise SpecificationError(
            f"{label}: environment variable {env_name.strip()!r} is not set; "
            "export it or set the value directly in the configuration"
        )
    raise SpecificationError(f"{label} is required; set the value or an environment variable name")


def load_spec(config: dict, *, base_dir: str | Path | None = None) -> BaselineSpec:
    """Parse and validate one experiment specification; fail before any execution.

    Relative harness.source.workspace, model.checkpoint_path and training.python
    paths resolve against ``base_dir`` (the configuration file's directory).
    """
    if not isinstance(config, dict):
        raise SpecificationError("Specification must be a mapping")
    schema = config.get("schema", SCHEMA)
    if schema != SCHEMA:
        raise SpecificationError(f"Unsupported specification schema {schema!r}")
    config = _resolve_paths(config, base_dir)

    harness_raw = _section(config, "harness")
    harness = HarnessSpec(
        name=_identifier(harness_raw.get("name"), "harness.name"),
        version=_identifier(harness_raw.get("version", "model-deployment-v1"), "harness.version"),
        image=harness_raw.get("image"),
        image_env=harness_raw.get("image_env"),
        config=_section(harness_raw, "config"),
        source=harness_raw.get("source"),
    )
    if harness.name not in HARNESSES:
        raise SpecificationError(
            f"harness.name {harness.name!r} is unsupported; choose one of {list(HARNESSES)}"
        )
    if harness.source is not None and not isinstance(harness.source, dict):
        raise SpecificationError("harness.source must be a mapping")

    model_raw = _section(config, "model")
    model = ModelSpec(
        name=model_raw.get("name"),
        api_base=model_raw.get("api_base"),
        api_base_env=model_raw.get("api_base_env"),
        api_key_env=_env_name(model_raw.get("api_key_env", "OPENAI_API_KEY"), "model.api_key_env"),
        checkpoint_path=model_raw.get("checkpoint_path"),
    )

    benchmark_raw = _section(config, "benchmark")
    train_ids = benchmark_raw.get("train_problem_ids", ()) or ()
    heldout_ids = benchmark_raw.get("heldout_problem_ids", ()) or ()
    benchmark = BenchmarkSpec(
        name=_identifier(benchmark_raw.get("name"), "benchmark.name"),
        config=_section(benchmark_raw, "config"),
        scorer_config=_section(benchmark_raw, "scorer_config"),
        timeout_seconds=_positive_float(
            benchmark_raw.get("timeout_seconds", 7200), "benchmark.timeout_seconds"
        ),
        num_samples=_positive_int(benchmark_raw.get("num_samples", 1), "benchmark.num_samples"),
        train_problem_ids=tuple(
            _identifier(item, "benchmark.train_problem_ids item") for item in train_ids
        ),
        heldout_problem_ids=tuple(
            _identifier(item, "benchmark.heldout_problem_ids item") for item in heldout_ids
        ),
    )
    if benchmark.name not in BENCHMARKS:
        raise SpecificationError(
            f"benchmark.name {benchmark.name!r} is unsupported; choose one of {list(BENCHMARKS)}"
        )

    algorithm_raw = _section(config, "algorithm")
    algorithm = AlgorithmSpec(
        name=_identifier(algorithm_raw.get("name"), "algorithm.name"),
        optimizer=_section(algorithm_raw, "optimizer"),
    )
    if algorithm.name not in ALGORITHMS:
        raise SpecificationError(
            f"algorithm.name {algorithm.name!r} is unsupported; choose one of {list(ALGORITHMS)}"
        )

    proposer_raw = config.get("proposer")
    proposer = None
    if proposer_raw is not None:
        proposer_raw = _section(config, "proposer")
        proposer = ProposerSpec(
            model=proposer_raw.get("model"),
            api_base=proposer_raw.get("api_base"),
            api_base_env=proposer_raw.get("api_base_env"),
            api_key_env=proposer_raw.get("api_key_env"),
            max_tokens=_positive_int(proposer_raw.get("max_tokens", 4096), "proposer.max_tokens"),
            request_timeout_s=_positive_float(
                proposer_raw.get("request_timeout_s", 300), "proposer.request_timeout_s"
            ),
            timeout_seconds=_positive_float(
                proposer_raw.get("timeout_seconds", 600), "proposer.timeout_seconds"
            ),
        )
        if proposer.api_key_env is not None:
            proposer = replace(
                proposer, api_key_env=_env_name(proposer.api_key_env, "proposer.api_key_env")
            )

    training_raw = config.get("training")
    training = None
    if training_raw is not None:
        training_raw = _section(config, "training")
        selection = training_raw.get("selection")
        training = TrainingSpec(
            python=training_raw.get("python"),
            gpu=_identifier(training_raw.get("gpu", "0"), "training.gpu"),
            harness=_identifier(
                training_raw.get("harness", "hebe_local_model"), "training.harness"
            ),
            harness_config=_section(training_raw, "harness_config"),
            timeout_seconds=_positive_float(
                training_raw.get("timeout_seconds", 86400), "training.timeout_seconds"
            ),
            library_path=training_raw.get("library_path"),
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
            seed=_positive_int(training_raw.get("seed", 23), "training.seed"),
            group_size=_positive_int(training_raw.get("group_size", 8), "training.group_size"),
            device=_identifier(training_raw.get("device", "cuda"), "training.device"),
            selection=None if selection is None else dict(selection),
        )
        if training.device not in {"cpu", "cuda"}:
            raise SpecificationError("training.device must be cpu or cuda")

    spec = BaselineSpec(
        harness=harness,
        model=model,
        benchmark=benchmark,
        algorithm=algorithm,
        proposer=proposer,
        training=training,
        max_trials=_positive_int(config.get("max_trials", 4), "max_trials"),
        run_id=config.get("run_id"),
    )
    if spec.run_id is not None:
        spec_run_id = _identifier(spec.run_id, "run_id")
        spec = replace(spec, run_id=spec_run_id)
    return _validate_capabilities(spec)


def _validate_capabilities(spec: BaselineSpec) -> BaselineSpec:
    algorithm = spec.algorithm.name
    benchmark = spec.benchmark.name
    if algorithm not in MODEL_ALGORITHMS + HARNESS_ALGORITHMS:  # pragma: no cover - guarded above
        raise SpecificationError(f"algorithm.name {algorithm!r} is unsupported")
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


def _validate_harness_arm(spec: BaselineSpec) -> None:
    model = spec.model
    if not model.name:
        raise SpecificationError(
            "harness arms require model.name (the target model name at the endpoint)"
        )
    if not model.api_base and not model.api_base_env:
        raise SpecificationError("harness arms require model.api_base or model.api_base_env")
    if (
        not spec.harness.image
        and not spec.harness.image_env
        and not IMAGE_ENV.get(spec.harness.name)
    ):
        raise SpecificationError(
            "harness arms require the immutable Podman image: set harness.image "
            "or harness.image_env"
        )
    if spec.algorithm.name == "meta_harness":
        source = spec.harness.source
        if not source:
            raise SpecificationError(
                "meta_harness requires harness.source with workspace and entrypoint"
            )
        workspace = source.get("workspace")
        entrypoint = source.get("entrypoint")
        if not isinstance(workspace, str) or not isinstance(entrypoint, str) or not entrypoint:
            raise SpecificationError("harness.source requires workspace and entrypoint paths")
        if not Path(workspace).is_dir():
            raise SpecificationError(f"harness.source.workspace {workspace!r} is not a directory")
        if not (Path(workspace) / entrypoint).is_file():
            raise SpecificationError(f"harness.source entrypoint {entrypoint!r} is missing")
    if spec.algorithm.name in ("gepa", "meta_harness") and spec.proposer is None:
        raise SpecificationError(
            f"{spec.algorithm.name} requires a proposer model configured separately "
            "from the target model"
        )
    if spec.algorithm.name == "meta_harness" and not spec.algorithm.optimizer.get("objective"):
        raise SpecificationError("meta_harness requires algorithm.optimizer.objective")


def _validate_model_arm(spec: BaselineSpec) -> None:
    model = spec.model
    if not model.checkpoint_path:
        raise SpecificationError(
            f"{spec.algorithm.name} requires model.checkpoint_path pointing at the local "
            "full Hugging Face safetensors checkpoint of the frozen baseline model"
        )
    if not Path(model.checkpoint_path).is_dir():
        raise SpecificationError(
            f"model.checkpoint_path {model.checkpoint_path!r} is not a directory"
        )
    training = spec.training
    if training is None:
        raise SpecificationError(f"{spec.algorithm.name} requires a training section")
    if training.harness not in {"hebe_local_model", "hebe_opencode"}:
        raise SpecificationError(
            "training.harness must be a checkpoint-v1 capable sampling harness "
            "(hebe_local_model or hebe_opencode); training-capable Pi sampling is "
            "pending the agreed AlphaDiana delivery"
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
    if spec.algorithm.name == "grpo" and training.group_size < 2:
        raise SpecificationError("grpo requires training.group_size >= 2")
    if spec.algorithm.name == "grpo" and training.harness == "hebe_opencode":
        raise SpecificationError(
            "hebe_opencode checkpoint capture is SFT-only; GRPO needs hebe_local_model "
            "or the pending training-capable Pi sampling delivery"
        )
    if spec.algorithm.name == "grpo" and (
        len(train_ids) * training.group_size % training.micro_batch_size
    ):
        raise SpecificationError(
            "grpo requires train problem count times group_size to divide into "
            "micro_batch_size batches"
        )
    if spec.algorithm.name == "sft" and training.selection is None:
        raise SpecificationError("sft requires training.selection with an explicit policy")
    if spec.algorithm.name == "sft":
        policy = training.selection.get("policy")
        if policy not in {"all_valid", "success_only", "score_threshold"}:
            raise SpecificationError("training.selection.policy is unsupported")
    inventory = _problem_inventory(spec)
    unknown = (set(train_ids) | set(heldout_ids)) - inventory
    if unknown:
        raise SpecificationError(
            f"train/held-out problems are outside the frozen benchmark inventory: {sorted(unknown)}"
        )


def _problem_inventory(spec: BaselineSpec) -> set[str]:
    config = spec.benchmark.config
    if spec.benchmark.name == "evox_problems":
        return {problem["id"] for problem in config.get("problems", [])}
    ids = config.get("problem_ids")
    if isinstance(ids, str):
        return {part.strip() for part in ids.split(",") if part.strip()}
    return {str(item) for item in ids or ()}


def task_ids(spec: BaselineSpec, authority: str) -> tuple[str, ...]:
    """Diana task IDs for one authority of the current benchmark family."""
    prefix = {"ale_bench": "ale_bench_", "evox_problems": "evox_"}[spec.benchmark.name]
    problems = _authority_problems(spec, authority)
    return tuple(f"{prefix}{problem}" for problem in problems)


def _authority_problems(spec: BaselineSpec, authority: str) -> tuple[str, ...]:
    benchmark = spec.benchmark
    if spec.algorithm.name in MODEL_ALGORITHMS and authority == "training":
        return benchmark.train_problem_ids
    if spec.algorithm.name in MODEL_ALGORITHMS and authority == "promotion":
        return benchmark.heldout_problem_ids
    if isinstance(benchmark.config.get("problem_ids"), str):
        return tuple(
            part.strip() for part in benchmark.config["problem_ids"].split(",") if part.strip()
        )
    return tuple(str(item) for item in benchmark.config.get("problem_ids", ()))


def merge_cli(config: dict, overrides: dict) -> dict:
    """Apply CLI selections on top of the YAML configuration; CLI wins."""
    merged = dict(config)
    harness = dict(_section(merged, "harness"))
    model = dict(_section(merged, "model"))
    benchmark = dict(_section(merged, "benchmark"))
    algorithm = dict(_section(merged, "algorithm"))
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


def read_yaml(path: str | Path) -> dict:
    document = yaml.safe_load(Path(path).read_text())
    if not isinstance(document, dict):
        raise SpecificationError(f"Configuration {str(path)!r} must be a YAML mapping")
    return document


def spec_digest(spec: BaselineSpec) -> str:
    return digest(spec.resolved())

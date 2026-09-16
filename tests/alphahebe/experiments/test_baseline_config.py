"""Baseline experiment specification parsing, validation and resolution."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from alphahebe.experiments.config import (
    BaselineSpec,
    SpecificationError,
    load_spec,
    merge_cli,
    read_yaml,
    task_ids,
)

ALE_NONE = {
    "schema": "alphahebe.baseline-experiment.v1",
    "harness": {
        "name": "pi",
        "image_env": "PI_HARNESS_IMAGE",
        "config": {"timeout": 3600, "system_prompt": "Solve the task."},
    },
    "model": {
        "name": "Qwen/Qwen3.6-35B-A3B",
        "api_base_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
    },
    "benchmark": {
        "name": "ale_bench",
        "config": {
            "lite_version": True,
            "problem_ids": ["ahc027", "ahc026"],
            "code_language": "cpp20",
        },
        "timeout_seconds": 7200,
    },
    "algorithm": {"name": "none"},
}


def ale_model_arm(algorithm: str, checkpoint: Path | None = None, **training_overrides) -> dict:
    training = {
        "python": "/opt/apollo-venv/bin/python",
        "gpu": "0",
        "harness": "hebe_local_model",
        "group_size": 8 if algorithm == "grpo" else 2,
        "micro_batch_size": 8 if algorithm == "grpo" else 2,
        "seed": 23,
    }
    if algorithm == "sft":
        training["selection"] = training_overrides.pop(
            "selection", {"policy": "success_only", "top_k_per_task": 2}
        )
    training.update(training_overrides)
    return {
        **ALE_NONE,
        "algorithm": {"name": algorithm},
        "model": {**ALE_NONE["model"], "checkpoint_path": str(checkpoint) if checkpoint else None},
        "benchmark": {
            **ALE_NONE["benchmark"],
            "train_problem_ids": ["ahc027"],
            "heldout_problem_ids": ["ahc026"],
        },
        "training": training,
    }


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    return directory


def test_loads_minimal_none_arm() -> None:
    spec = load_spec(ALE_NONE)
    assert spec.harness.name == "pi"
    assert spec.model.name == "Qwen/Qwen3.6-35B-A3B"
    assert spec.algorithm.name == "none"
    assert spec.benchmark.name == "ale_bench"
    assert spec.default_run_id == "pi-qwen-none-ale"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"harness": {"name": "openclaw"}}, "harness.name"),
        ({"algorithm": {"name": "dpo"}}, "algorithm.name"),
        ({"benchmark": {"name": "mmlu"}}, "benchmark.name"),
        ({"schema": "other.v9"}, "schema"),
        ({"benchmark": {"name": "ale_bench", "timeout_seconds": 0}}, "timeout_seconds"),
        ({"model": {"api_key_env": "not a name"}}, "api_key_env"),
    ],
)
def test_rejects_unknown_selections(mutation: dict, message: str) -> None:
    config = dict(ALE_NONE)
    for key, value in mutation.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    with pytest.raises(SpecificationError, match=message):
        load_spec(config)


def test_rejects_hle_optimization_arms() -> None:
    config = {
        **ALE_NONE,
        "benchmark": {"name": "hle_verified", "config": {"max_tasks": 10}},
        "algorithm": {"name": "gepa"},
        "proposer": {"model": "gpt-5.6"},
    }
    with pytest.raises(SpecificationError, match="final-audit"):
        load_spec(config)


def test_meta_harness_requires_source_workspace_and_objective(tmp_path) -> None:
    config = {
        **ALE_NONE,
        "algorithm": {"name": "meta_harness"},
        "proposer": {"model": "gpt-5.6"},
    }
    with pytest.raises(SpecificationError, match="harness.source"):
        load_spec(config)
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default function (pi) {}\n")
    config["harness"] = {
        **config["harness"],
        "source": {"workspace": str(extension), "entrypoint": "candidate.ts"},
    }
    with pytest.raises(SpecificationError, match="objective"):
        load_spec(config)
    config["algorithm"] = {"name": "meta_harness", "optimizer": {"objective": "Improve."}}
    assert load_spec(config).harness.source["entrypoint"] == "candidate.ts"


def test_rejects_model_arms_without_checkpoint(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="checkpoint_path"):
        load_spec(ale_model_arm("sft"))
    missing = checkpoint.parent / "absent"
    config = ale_model_arm("sft", checkpoint=missing)
    with pytest.raises(SpecificationError, match="is not a directory"):
        load_spec(config)


def test_rejects_model_arms_without_frozen_split(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint)
    config["benchmark"] = {
        **config["benchmark"],
        "train_problem_ids": [],
        "heldout_problem_ids": [],
    }
    with pytest.raises(SpecificationError, match="train_problem_ids"):
        load_spec(config)


def test_rejects_overlapping_train_and_heldout_problems(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint)
    config["benchmark"] = {
        **config["benchmark"],
        "train_problem_ids": ["ahc027"],
        "heldout_problem_ids": ["ahc027"],
    }
    with pytest.raises(SpecificationError, match="disjoint"):
        load_spec(config)


def test_rejects_problems_outside_the_frozen_inventory(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint)
    config["benchmark"] = {
        **config["benchmark"],
        "train_problem_ids": ["ahc999"],
        "heldout_problem_ids": ["ahc026"],
    }
    with pytest.raises(SpecificationError, match="inventory"):
        load_spec(config)


def test_rejects_invalid_grpo_training_shapes(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="micro_batch_size"):
        load_spec(ale_model_arm("grpo", checkpoint=checkpoint, micro_batch_size=3))
    with pytest.raises(SpecificationError, match="group_size"):
        load_spec(ale_model_arm("grpo", checkpoint=checkpoint, group_size=1))
    with pytest.raises(SpecificationError, match="SFT-only"):
        load_spec(ale_model_arm("grpo", checkpoint=checkpoint, harness="hebe_opencode"))


def test_rejects_sft_without_valid_selection_policy(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="policy"):
        load_spec(ale_model_arm("sft", checkpoint=checkpoint, selection={"policy": "nearest"}))


def test_rejects_unknown_training_harness(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="checkpoint-v1"):
        load_spec(ale_model_arm("sft", checkpoint=checkpoint, harness="pi"))


def test_resolves_paths_relative_to_the_configuration_directory(tmp_path) -> None:
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default 1;\n")
    config = {
        **ALE_NONE,
        "harness": {
            **ALE_NONE["harness"],
            "source": {"workspace": "extension", "entrypoint": "candidate.ts"},
        },
        "algorithm": {"name": "meta_harness", "optimizer": {"objective": "Improve."}},
        "proposer": {"model": "gpt-5.6"},
    }
    spec = load_spec(config, base_dir=tmp_path)
    assert spec.harness.source["workspace"] == str(extension)


def test_merge_cli_overrides_identity_choices() -> None:
    merged = merge_cli(ALE_NONE, {"algorithm": "gepa", "model": "other-model"})
    assert merged["algorithm"]["name"] == "gepa"
    assert merged["model"]["name"] == "other-model"
    assert merged["harness"]["name"] == "pi"


def test_task_ids_follow_authority_and_algorithm(checkpoint: Path) -> None:
    spec = load_spec(ale_model_arm("grpo", checkpoint=checkpoint))
    assert task_ids(spec, "training") == ("ale_bench_ahc027",)
    assert task_ids(spec, "promotion") == ("ale_bench_ahc026",)
    none = load_spec(ALE_NONE)
    assert task_ids(none, "promotion") == ("ale_bench_ahc027", "ale_bench_ahc026")


def test_shipped_configurations_load_or_name_their_prerequisites() -> None:
    repository = Path(__file__).parents[3] / "configs" / "baselines"
    expected_failures = {
        "pi_qwen_sft_ale.yaml": re.compile(r"checkpoint_path"),
        "pi_qwen_grpo_ale.yaml": re.compile(r"checkpoint_path"),
    }
    for path in sorted(repository.glob("*.yaml")):
        config = read_yaml(path)
        if path.name in expected_failures:
            with pytest.raises(SpecificationError, match=expected_failures[path.name]):
                load_spec(config, base_dir=repository)
            continue
        assert isinstance(load_spec(config, base_dir=repository), BaselineSpec)

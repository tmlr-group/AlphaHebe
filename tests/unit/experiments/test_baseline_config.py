"""Baseline experiment specification parsing, validation and resolution."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from alphahebe.workflows.baselines.config import (
    BaselineSpec,
    SpecificationError,
    load_spec,
    merge_cli,
    read_yaml,
    task_ids,
)
from alphahebe.workflows.baselines.dispatch import _legacy_from_unified
from alphahebe.workflows.baselines.runner import _agent_material, _envelope_kwargs
from alphahebe.workflows.baselines.unified import compile_config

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

TRAINER_PYTHON = sys.executable


def ale_model_arm(algorithm: str, checkpoint: Path | None = None, **training_overrides) -> dict:
    training = {
        "python": TRAINER_PYTHON,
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
    # Deep-copy the base: tests mutate the returned config in place and must
    # never pollute the shared ALE_NONE constant. Model arms read neither the
    # harness endpoint block nor the model endpoint fields.
    base = json.loads(json.dumps(ALE_NONE))
    return {
        **base,
        "harness": {"name": base["harness"]["name"]},
        "algorithm": {"name": algorithm},
        "model": {
            "name": base["model"]["name"],
            "checkpoint_path": str(checkpoint) if checkpoint else None,
        },
        "benchmark": {
            **base["benchmark"],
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


def test_training_allocator_strategy_is_explicit_and_validated(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint, allocator_strategy="expandable_segments")
    assert load_spec(config).training.allocator_strategy == "expandable_segments"
    config["training"]["allocator_strategy"] = "arbitrary"
    with pytest.raises(SpecificationError, match="training.allocator_strategy"):
        load_spec(config)


def test_route_replay_is_explicit_and_does_not_relax_numeric_limit(checkpoint: Path) -> None:
    config = ale_model_arm("grpo", checkpoint)
    assert load_spec(config).training.replay_rollout_routes is False
    config["training"]["replay_rollout_routes"] = True
    spec = load_spec(config)
    assert spec.training.replay_rollout_routes is True
    assert spec.training.max_rollout_logprob_error == 0.05


@pytest.mark.parametrize("value", [1, "true", None])
def test_route_replay_requires_a_boolean(checkpoint: Path, value) -> None:
    with pytest.raises(SpecificationError, match="replay_rollout_routes must be boolean"):
        load_spec(ale_model_arm("grpo", checkpoint, replay_rollout_routes=value))


def mutate(base: dict, **sections) -> dict:
    config = dict(base)
    for key, value in sections.items():
        if isinstance(value, dict) and isinstance(config.get(key), dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


def test_loads_minimal_none_arm() -> None:
    spec = load_spec(ALE_NONE)
    assert spec.harness.name == "pi"
    assert spec.model.name == "Qwen/Qwen3.6-35B-A3B"
    assert spec.algorithm.name == "none"
    assert spec.benchmark.name == "ale_bench"
    assert spec.default_run_id == "pi-qwen3-6-35b-a3b-none-ale"


@pytest.mark.parametrize(
    ("harness", "benchmark", "benchmark_config", "expected_task_id"),
    [
        (
            "terminus2_native",
            "terminal_bench2",
            lambda root: {"tasks_dir": str(root), "task_ids": ["fixture-task"]},
            "tb2_fixture-task",
        ),
        (
            "mini_swe_agent",
            "swe_bench",
            lambda root: {
                "dataset": "fixture/dataset",
                "split": "test",
                "task_ids": ["fixture-task"],
            },
            "swe_fixture-task",
        ),
    ],
)
def test_engineering_native_targets_are_supported(
    tmp_path: Path,
    harness: str,
    benchmark: str,
    benchmark_config,
    expected_task_id: str,
) -> None:
    config = mutate(
        ALE_NONE,
        harness={"name": harness, "version": "2", "image_env": None, "config": {}},
        benchmark={"name": benchmark, "config": benchmark_config(tmp_path)},
        model={
            "name": "fixture-model",
            "api_base": "https://solver.example/v1",
            "api_key_env": "OPENAI_API_KEY",
        },
    )
    config["model"].pop("api_base_env")
    spec = load_spec(config)
    assert spec.harness.name == harness
    assert spec.benchmark.name == benchmark
    tag = "tb2" if benchmark == "terminal_bench2" else "swe"
    assert spec.default_run_id.endswith(f"none-{tag}")
    assert task_ids(spec, "promotion") == (expected_task_id,)
    assert "image" not in _agent_material(spec)["config"]
    public_keys = _envelope_kwargs(spec, "promotion", credentials=False)["public_metadata_keys"]
    if benchmark == "terminal_bench2":
        assert {"docker_image", "task_dir", "tests_dir"} <= set(public_keys)
    else:
        assert {"instance_id", "repo", "base_commit"} <= set(public_keys)
        assert "test_patch" not in public_keys
    assert "execution_id" in public_keys


def test_source_snapshot_provenance_is_explicit_and_not_promotable() -> None:
    config = mutate(ALE_NONE, benchmark={"provenance_mode": "source_snapshot"})
    spec = load_spec(config)
    envelope = _envelope_kwargs(spec, "promotion", credentials=False)
    assert envelope["provenance_mode"] == "source_snapshot"
    assert envelope["configuration"]["task_retries"] == 0
    assert spec.resolved()["benchmark"]["provenance_mode"] == "source_snapshot"
    config["acceptance"] = {"promotion": "disabled"}
    assert load_spec(config).acceptance.promotion == "disabled"
    unified = {
        "schema": "alphahebe.baseline-unified.v1",
        "method": "none",
        "mode": "baseline",
        "target": {
            "harness": "pi",
            "runtime": "diana",
            "model": {
                "name": "fixture-model",
                "api_base": "https://solver.example/v1",
                "api_key_env": "OPENAI_API_KEY",
            },
            "config": {},
        },
        "artifact": {"kind": "prompt"},
        "measurement": {"benchmark": config["benchmark"]},
    }
    legacy = _legacy_from_unified(compile_config(unified))
    assert legacy["acceptance"] == {"promotion": "disabled"}

    config["benchmark"]["provenance_mode"] = "unreviewed"
    with pytest.raises(SpecificationError, match="provenance_mode"):
        load_spec(config)

    assert "provenance_mode" not in load_spec(ALE_NONE).resolved()["benchmark"]
    assert "task_retries" not in load_spec(ALE_NONE).resolved()["benchmark"]


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"harness": {"name": "openclaw"}}, "harness.name"),
        ({"algorithm": {"name": "dpo"}}, "algorithm.name"),
        ({"benchmark": {"name": "mmlu"}}, "benchmark.name"),
        ({"schema": "other.v9"}, "schema"),
        ({"benchmark": {"name": "ale_bench", "timeout_seconds": 0}}, "timeout_seconds"),
        ({"model": {"api_key_env": "not a name"}}, "api_key_env"),
        ({"harness": {"image": 123}}, "harness.image must be"),
        ({"harness": {"image_env": 5}}, "harness.image_env"),
    ],
)
def test_rejects_unknown_selections_and_malformed_values(mutation: dict, message: str) -> None:
    with pytest.raises(SpecificationError, match=message):
        load_spec(mutate(ALE_NONE, **mutation))


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"gruop_size": 4}, "Unknown training keys"),
        ({"training": {"gruop_size": 4}}, "Unknown training keys"),
        ({"num_samples": 5}, "Unknown top-level keys"),
        ({"benchmark": {"num_sample": 5}}, "Unknown benchmark keys"),
    ],
)
def test_rejects_unknown_structural_keys(mutation: dict, message: str) -> None:
    base = dict(ALE_NONE)
    if "gruop_size" in mutation:
        base["training"] = mutation
    else:
        base = mutate(base, **mutation)
    with pytest.raises(SpecificationError, match=message):
        load_spec(base)


def test_rejects_hle_optimization_arms() -> None:
    config = mutate(
        ALE_NONE,
        benchmark={"name": "hle_verified", "config": {"max_tasks": 10}},
        algorithm={"name": "gepa"},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="final-audit"):
        load_spec(config)


def test_harness_config_must_not_override_frozen_inputs() -> None:
    for key in ("image", "model", "api_base", "api_key"):
        config = mutate(ALE_NONE, harness={"config": {key: "other"}})
        with pytest.raises(SpecificationError, match="frozen inputs"):
            load_spec(config)


def test_image_env_must_belong_to_the_selected_harness() -> None:
    config = mutate(ALE_NONE, harness={"image_env": "DEEPSEEK_HARNESS_IMAGE"})
    with pytest.raises(SpecificationError, match="other harness"):
        load_spec(config)
    assert load_spec(ALE_NONE).harness.image_env == "PI_HARNESS_IMAGE"


def test_endpoint_and_credential_env_defaults_are_restored() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1}},
        proposer={"model": "gpt-5.6"},
    )
    config["model"] = {
        "name": config["model"]["name"],
        "api_key_env": config["model"]["api_key_env"],
    }
    spec = load_spec(config)
    assert spec.model.api_base_env == "OPENAI_BASE_URL"
    assert spec.proposer.api_key_env is None
    assert spec.proposer.api_base_env == "OPENAI_BASE_URL"


def test_meta_harness_requires_source_workspace_and_objective(tmp_path) -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "meta_harness"},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="harness.source"):
        load_spec(config)
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default function (pi) {}\n")
    config = mutate(config, harness={"source": {"workspace": str(extension)}})
    with pytest.raises(SpecificationError, match="entrypoint"):
        load_spec(config)
    config = mutate(
        config,
        harness={"source": {"workspace": str(extension), "entrypoint": "candidate.ts"}},
    )
    with pytest.raises(SpecificationError, match="objective"):
        load_spec(config)
    config = mutate(
        config, algorithm={"name": "meta_harness", "optimizer": {"objective": "Improve."}}
    )
    assert load_spec(config).harness.source["entrypoint"] == "candidate.ts"


def test_meta_harness_rejects_incompatible_structured_chat_options(tmp_path) -> None:
    (tmp_path / "candidate.ts").write_text("export default function (pi) {}\n")
    base = mutate(
        ALE_NONE,
        harness={"source": {"workspace": str(tmp_path), "entrypoint": "candidate.ts"}},
        proposer={"model": "fixture"},
    )
    for override, message in (
        ({"kind": "unknown"}, "kind must be"),
        ({"kind": "structured_chat", "auth_file": "/tmp/auth.json"}, "not supported"),
        ({"kind": "structured_chat", "max_tokens": None}, "must not be null"),
        ({"kind": "structured_chat", "enable_thinking": "false"}, "must be a boolean"),
    ):
        config = mutate(
            base,
            algorithm={
                "name": "meta_harness",
                "optimizer": {"objective": "Improve.", "proposer": override},
            },
        )
        with pytest.raises(SpecificationError, match=message):
            load_spec(config)


@pytest.mark.parametrize(
    ("method", "optimizer"),
    [
        ("gepa", {"objective": "no"}),
        ("meta_harness", {"steps": 2}),
    ],
)
def test_optimizer_keys_must_match_the_method(tmp_path, method: str, optimizer: dict) -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": method, "optimizer": optimizer},
        proposer={"model": "gpt-5.6"},
    )
    if method == "meta_harness":
        (tmp_path / "candidate.ts").write_text("export default function (pi) {}\n")
        config = mutate(
            config,
            harness={"source": {"workspace": str(tmp_path), "entrypoint": "candidate.ts"}},
        )
    with pytest.raises(SpecificationError, match="optimizer keys"):
        load_spec(config)


def test_optimization_arms_require_a_proposer_model() -> None:
    config = mutate(ALE_NONE, algorithm={"name": "gepa", "optimizer": {"steps": 1}})
    with pytest.raises(SpecificationError, match="proposer model"):
        load_spec(config)
    config = mutate(config, proposer={"api_base": "http://x/v1"})
    with pytest.raises(SpecificationError, match="proposer.model"):
        load_spec(config)


def test_rejects_model_arms_without_checkpoint(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="checkpoint_path"):
        load_spec(ale_model_arm("sft"))
    missing = checkpoint.parent / "absent"
    config = ale_model_arm("sft", checkpoint=missing)
    with pytest.raises(SpecificationError, match="is not a directory"):
        load_spec(config)


def test_rejects_model_arms_without_trainer_python(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint, python="/nonexistent/python")
    with pytest.raises(SpecificationError, match="training.python"):
        load_spec(config)
    config = ale_model_arm("sft", checkpoint=checkpoint)
    del config["training"]["python"]
    with pytest.raises(SpecificationError, match="training.python"):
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


def test_grpo_accepts_lora_and_divisible_multi_gpu(checkpoint: Path) -> None:
    config = ale_model_arm("grpo", checkpoint=checkpoint)
    config["training"]["lora"] = {"rank": 8, "alpha": 16}
    assert load_spec(config).training.lora == (8, 16)
    config["training"]["gpu"] = "3,4"
    config["training"]["micro_batch_size"] = 4
    assert load_spec(config).training.gpu == "3,4"
    config["training"]["micro_batch_size"] = 8
    with pytest.raises(SpecificationError, match="global micro_batch_size"):
        load_spec(config)


def test_rejects_invalid_grpo_training_shapes(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="micro_batch_size"):
        load_spec(ale_model_arm("grpo", checkpoint=checkpoint, micro_batch_size=3))
    with pytest.raises(SpecificationError, match="group_size"):
        load_spec(ale_model_arm("grpo", checkpoint=checkpoint, group_size=1))
    assert (
        load_spec(
            ale_model_arm("grpo", checkpoint=checkpoint, harness="hebe_opencode")
        ).training.harness
        == "hebe_opencode"
    )


def test_rejects_sft_selection_errors_at_load_time(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint)
    del config["training"]["selection"]
    with pytest.raises(SpecificationError, match="requires training.selection"):
        load_spec(config)
    with pytest.raises(SpecificationError, match="Unknown training.selection keys"):
        load_spec(
            ale_model_arm("sft", checkpoint=checkpoint, selection={"policy": "all_valid", "x": 1})
        )
    with pytest.raises(SpecificationError, match="min_selected_trajectories"):
        load_spec(
            ale_model_arm(
                "sft",
                checkpoint=checkpoint,
                selection={"policy": "success_only", "min_selected_trajectories": 2},
            )
        )
    with pytest.raises(SpecificationError, match="training.selection is invalid"):
        load_spec(
            ale_model_arm(
                "sft",
                checkpoint=checkpoint,
                selection={"policy": "all_valid", "on_insufficient": "skip"},
            )
        )


def test_rejects_unknown_training_harness(checkpoint: Path) -> None:
    with pytest.raises(SpecificationError, match="checkpoint-v1"):
        load_spec(ale_model_arm("sft", checkpoint=checkpoint, harness="pi"))


def test_evox_configuration_is_validated_at_load_time(tmp_path) -> None:
    repository = tmp_path / "skydiscover"
    repository.mkdir()
    problems = [{"id": "third_autocorr_ineq", "path": "benchmarks/math/third_autocorr_ineq"}]
    config = mutate(
        ALE_NONE,
        benchmark={
            "name": "evox_problems",
            "config": {"repository_path": str(repository), "revision": "0" * 40},
        },
    )
    with pytest.raises(SpecificationError, match="non-empty problems list"):
        load_spec(config)
    config["benchmark"]["config"]["problems"] = problems
    assert load_spec(config).benchmark.name == "evox_problems"
    config["benchmark"]["config"]["revision"] = "short"
    with pytest.raises(SpecificationError, match="40-hex revision"):
        load_spec(config)
    config["benchmark"]["config"]["revision"] = "0bc83643672d4f68a5f89998617a639d85e7318b"
    assert load_spec(config).benchmark.name == "evox_problems"
    config["benchmark"]["config"]["problems"] = [{"id": "p", "path": "x", "mode": "other"}]
    with pytest.raises(SpecificationError, match="unknown mode"):
        load_spec(config)
    config["benchmark"]["config"]["problems"] = [
        {"id": "p", "path": "x"},
        {"id": "p", "path": "x"},
    ]
    with pytest.raises(SpecificationError, match="duplicate"):
        load_spec(config)


def test_evox_repository_path_must_exist() -> None:
    config = mutate(
        ALE_NONE,
        benchmark={
            "name": "evox_problems",
            "config": {
                "repository_path": str(Path("/nonexistent/skydiscover")),
                "revision": "0" * 40,
                "problems": [{"id": "p", "path": "x"}],
            },
        },
    )
    with pytest.raises(SpecificationError, match="repository_path"):
        load_spec(config)


def test_ale_bench_requires_a_frozen_problem_inventory() -> None:
    config = mutate(ALE_NONE, benchmark={"config": {"lite_version": True}})
    with pytest.raises(SpecificationError, match="problem_ids"):
        load_spec(config)


@pytest.mark.parametrize("ids", [5, True, {"ahc027": None}, [1, 2], [None], []])
def test_ale_bench_problem_inventory_shape_is_validated(ids) -> None:
    config = mutate(ALE_NONE, benchmark={"config": {"lite_version": True, "problem_ids": ids}})
    with pytest.raises(SpecificationError):
        load_spec(config)


def test_ale_bench_rejects_duplicate_problem_ids() -> None:
    config = mutate(
        ALE_NONE,
        benchmark={"config": {"lite_version": True, "problem_ids": ["ahc027", "ahc027"]}},
    )
    with pytest.raises(SpecificationError, match="duplicate"):
        load_spec(config)


def test_non_finite_numbers_are_rejected_at_load_time() -> None:
    config = mutate(ALE_NONE, algorithm={"name": "gepa", "optimizer": {"steps": 1}})
    config["proposer"] = {"model": "gpt-5.6", "request_timeout_s": float("inf")}
    with pytest.raises(SpecificationError, match="finite"):
        load_spec(config)
    grpo = ale_model_arm("grpo", checkpoint=Path(TRAINER_PYTHON).parent)
    grpo["training"]["learning_rate"] = float("inf")
    with pytest.raises(SpecificationError, match="finite"):
        load_spec(grpo)


def test_non_canonicalizable_free_form_values_are_rejected_at_load_time() -> None:
    config = mutate(ALE_NONE, harness={"config": {1: "x"}})
    with pytest.raises(SpecificationError, match="non-empty strings"):
        load_spec(config)
    config = mutate(ALE_NONE, harness={"config": {"timeout": float("nan")}})
    with pytest.raises(SpecificationError, match="serializable"):
        load_spec(config)


def test_literal_and_env_pairs_are_rejected(tmp_path) -> None:
    with pytest.raises(SpecificationError, match="image and image_env"):
        load_spec(mutate(ALE_NONE, harness={"image": "sha256:" + "0" * 64}))
    config = mutate(ALE_NONE, model={"api_base": "http://x/v1"})
    with pytest.raises(SpecificationError, match="api_base and api_base_env"):
        load_spec(config)
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1}},
        proposer={
            "model": "gpt-5.6",
            "api_base": "http://x/v1",
            "api_base_env": "OPENAI_BASE_URL",
        },
    )
    with pytest.raises(SpecificationError, match="api_base and api_base_env"):
        load_spec(config)


def test_non_sft_arms_reject_selection(checkpoint: Path) -> None:
    config = ale_model_arm("grpo", checkpoint=checkpoint, selection={"policy": "all_valid"})
    with pytest.raises(SpecificationError, match="sft only"):
        load_spec(config)


@pytest.mark.parametrize("algorithm", ["gepa", "meta_harness", "none"])
def test_non_model_arms_reject_training_sections(algorithm, tmp_path) -> None:
    config = ale_model_arm("grpo", checkpoint=Path(TRAINER_PYTHON))
    config["algorithm"]["name"] = algorithm
    if algorithm == "gepa":
        config["algorithm"]["optimizer"] = {"steps": 1}
        config["proposer"] = {"model": "gpt-5.6"}
    if algorithm == "meta_harness":
        (tmp_path / "candidate.ts").write_text("export default function (pi) {}\n")
        config["harness"]["source"] = {"workspace": str(tmp_path), "entrypoint": "candidate.ts"}
        config["algorithm"]["optimizer"] = {"objective": "Improve."}
    with pytest.raises(SpecificationError, match="training applies to sft, grpo and codapo"):
        load_spec(config)


def test_ale_list_problem_ids_are_normalized() -> None:
    config = mutate(
        ALE_NONE,
        benchmark={"config": {"lite_version": True, "problem_ids": [" ahc027 ", "ahc026"]}},
    )
    spec = load_spec(config)
    assert spec.benchmark.config["problem_ids"] == ["ahc027", "ahc026"]
    assert task_ids(spec, "promotion") == ("ale_bench_ahc027", "ale_bench_ahc026")


def test_duplicate_split_ids_are_rejected(checkpoint: Path) -> None:
    config = ale_model_arm("sft", checkpoint=checkpoint)
    config["benchmark"]["train_problem_ids"] = ["ahc027", "ahc027"]
    with pytest.raises(SpecificationError, match="repeat"):
        load_spec(config)


def test_optimizer_connection_overrides_must_be_mappings() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"reflection": None}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="reflection"):
        load_spec(config)


def test_seed_zero_is_accepted(checkpoint: Path) -> None:
    config = ale_model_arm("grpo", checkpoint=checkpoint, seed=0)
    assert load_spec(config).training.seed == 0


def test_resolves_paths_relative_to_the_configuration_directory(tmp_path) -> None:
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default 1;\n")
    config = mutate(
        ALE_NONE,
        harness={
            "source": {"workspace": "extension", "entrypoint": "candidate.ts"},
        },
        algorithm={"name": "meta_harness", "optimizer": {"objective": "Improve."}},
        proposer={"model": "gpt-5.6"},
    )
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


def test_shipped_configurations_load_or_name_their_prerequisites(tmp_path) -> None:
    repository = Path(__file__).parents[3] / "tests/fixtures/legacy_examples/comparison_recipes"
    assert repository.is_dir(), "shipped baseline configurations are missing"
    paths = sorted(repository.glob("*.yaml"))
    assert paths, "shipped baseline configuration set is empty"
    expected_failures = {
        "deepseek_qwen_sft_ale.yaml": ("model", "checkpoint_path", r"checkpoint_path"),
        "deepseek_qwen_grpo_ale.yaml": ("model", "checkpoint_path", r"checkpoint_path"),
        "pi_qwen_sft_ale.yaml": ("model", "checkpoint_path", r"checkpoint_path"),
        "pi_qwen_grpo_ale.yaml": ("model", "checkpoint_path", r"checkpoint_path"),
        "pi_qwen_gepa_evox.yaml": (
            ("benchmark", "config"),
            "repository_path",
            r"repository_path",
        ),
    }
    for arm in ("none", "meta_harness", "sft", "grpo"):
        expected_failures[f"pi_qwen_{arm}_evox.yaml"] = (
            ("benchmark", "config"),
            "repository_path",
            r"repository_path",
        )
    for path in paths:
        config = read_yaml(path)
        if config["algorithm"]["name"] == "grpo":
            assert config["training"]["max_rollout_logprob_error"] == 1.0
        if path.name in expected_failures:
            # The placeholder prerequisite paths may genuinely exist on a
            # provisioned machine; point them at guaranteed-missing paths so
            # the named-prerequisite rejection holds everywhere.
            sections, key, message = expected_failures[path.name]
            local = json.loads(json.dumps(config))
            section = local
            for part in sections if isinstance(sections, tuple) else (sections,):
                section = section[part]
            section[key] = str(tmp_path / f"absent-{path.stem}")
            with pytest.raises(SpecificationError, match=message):
                load_spec(local, base_dir=repository)
            continue
        assert isinstance(load_spec(config, base_dir=repository), BaselineSpec)


@pytest.mark.parametrize("arm", ["none", "meta_harness", "sft", "grpo"])
def test_evox_pi_presets_bind_frozen_problem_inventory(arm, tmp_path, checkpoint) -> None:
    directory = Path(__file__).parents[3] / "tests/fixtures/legacy_examples/comparison_recipes"
    config = read_yaml(directory / f"pi_qwen_{arm}_evox.yaml")
    config["benchmark"]["config"]["repository_path"] = str(tmp_path)
    if arm in {"sft", "grpo"}:
        config["model"]["checkpoint_path"] = str(checkpoint)
        config["training"]["python"] = sys.executable
        config["training"]["harness_config"]["inference_python"] = sys.executable

    spec = load_spec(config, base_dir=directory)
    assert spec.algorithm.name == arm
    if arm in {"sft", "grpo"}:
        assert task_ids(spec, "training") == ("evox_circle_packing",)
        assert task_ids(spec, "promotion") == ("evox_third_autocorr_ineq",)
    else:
        assert task_ids(spec, "promotion") == ("evox_circle_packing", "evox_third_autocorr_ineq")


def test_comma_only_problem_inventory_is_rejected() -> None:
    config = mutate(ALE_NONE, benchmark={"config": {"lite_version": True, "problem_ids": " , "}})
    with pytest.raises(SpecificationError, match="at least one problem"):
        load_spec(config)


def test_string_problem_inventory_is_normalized() -> None:
    config = mutate(
        ALE_NONE, benchmark={"config": {"lite_version": True, "problem_ids": " ahc027 , ahc026 "}}
    )
    spec = load_spec(config)
    assert spec.benchmark.config["problem_ids"] == ["ahc027", "ahc026"]


def test_optimizer_connection_overrides_reject_unknown_keys() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1, "reflection": {"request_timeout": 1}}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="reflection.*request_timeout|not supported"):
        load_spec(config)


def test_string_problem_inventory_rejects_duplicates() -> None:
    config = mutate(
        ALE_NONE, benchmark={"config": {"lite_version": True, "problem_ids": "ahc027, ahc027"}}
    )
    with pytest.raises(SpecificationError, match="duplicate"):
        load_spec(config)


def test_optimizer_overrides_reject_null_values() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1, "reflection": {"temperature": None}}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="must not be null"):
        load_spec(config)


def test_optimizer_budget_keys_are_validated_at_load() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1, "budget": {"task_call": 3}}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="budget keys"):
        load_spec(config)


def test_proposer_auth_file_is_a_baseline_override(tmp_path) -> None:
    import subprocess

    workspace = tmp_path / "extension"
    workspace.mkdir()
    (workspace / "candidate.ts").write_text("export default function (pi) {}\n")
    for command in (
        ("init", "--quiet"),
        ("add", "candidate.ts"),
        (
            "-c",
            "user.name=Hebe",
            "-c",
            "user.email=hebe@example.invalid",
            "commit",
            "--quiet",
            "-m",
            "baseline",
        ),
    ):
        subprocess.run(["git", "-C", str(workspace), *command], check=True)
    config = {
        **ALE_NONE,
        "harness": {
            "name": "pi",
            "image": "sha256:" + "0" * 64,
            "source": {"workspace": str(workspace), "entrypoint": "candidate.ts"},
        },
        "algorithm": {
            "name": "meta_harness",
            "optimizer": {"objective": "Improve.", "proposer": {"auth_file": "/tmp/auth.json"}},
        },
        "proposer": {"model": "gpt-5.6", "api_base": "http://127.0.0.1:8000/v1"},
    }
    spec = load_spec(config)
    assert spec.algorithm.optimizer["proposer"] == {"auth_file": "/tmp/auth.json"}


def test_yaml_repeated_mapping_keys_are_rejected(tmp_path) -> None:
    document = tmp_path / "duplicated.yaml"
    document.write_text(
        "schema: alphahebe.baseline-experiment.v1\n"
        "algorithm:\n"
        "  name: none\n"
        "algorithm:\n"
        "  name: gepa\n"
    )
    with pytest.raises(SpecificationError, match="repeats mapping key 'algorithm'"):
        read_yaml(document)


def test_yaml_merge_keys_and_aliases_load_and_duplicates_still_rejected(tmp_path) -> None:
    merged = tmp_path / "merged.yaml"
    merged.write_text(
        "defaults: &defaults\n"
        "  api_base_env: OPENAI_BASE_URL\n"
        "  api_key_env: OPENAI_API_KEY\n"
        "model:\n"
        "  <<: *defaults\n"
        "  name: Qwen/Qwen3.6-35B-A3B\n"
        "proposer: *defaults\n"
    )
    document = read_yaml(merged)
    assert document["model"] == {
        "api_base_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
        "name": "Qwen/Qwen3.6-35B-A3B",
    }
    assert document["proposer"] == {
        "api_base_env": "OPENAI_BASE_URL",
        "api_key_env": "OPENAI_API_KEY",
    }
    nested = tmp_path / "nested.yaml"
    nested.write_text(
        "benchmark:\n  config:\n    problem_ids: [ahc027]\n    problem_ids: [ahc026]\n"
    )
    with pytest.raises(SpecificationError, match="repeats mapping key 'problem_ids'"):
        read_yaml(nested)


def test_specification_error_is_exported_from_the_package() -> None:
    from alphahebe.workflows.baselines import SpecificationError as exported

    assert exported is SpecificationError


def test_duplicate_keys_inside_merge_value_blocks_are_rejected(tmp_path) -> None:
    for name, body in (
        ("inline", "model:\n  <<:\n    api_base_env: A\n    api_base_env: B\n"),
        ("anchored", "model: &m\n  <<: &d\n    api_base_env: A\n    api_base_env: B\n"),
        ("sequence", "model:\n  <<:\n    - name: A\n      name: B\n"),
    ):
        document = tmp_path / f"{name}.yaml"
        document.write_text(body)
        with pytest.raises(SpecificationError, match="repeats mapping key"):
            read_yaml(document)


def test_explicit_keys_still_override_merged_anchors(tmp_path) -> None:
    document = tmp_path / "override.yaml"
    document.write_text(
        "defaults: &d\n"
        "  api_base_env: OPENAI_BASE_URL\n"
        "model:\n"
        "  <<: *d\n"
        "  api_base_env: OTHER_BASE\n"
    )
    assert read_yaml(document)["model"]["api_base_env"] == "OTHER_BASE"


def test_harness_source_keys_and_scope_are_validated(tmp_path) -> None:
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default function (pi) {}\n")
    source = {"workspace": str(extension), "entrypoint": "candidate.ts", "revision": "0" * 40}
    config = {
        **ALE_NONE,
        "harness": {**ALE_NONE["harness"], "source": source},
        "algorithm": {"name": "meta_harness", "optimizer": {"objective": "Improve."}},
        "proposer": {"model": "gpt-5.6"},
    }
    with pytest.raises(SpecificationError, match="Unknown harness.source keys"):
        load_spec(config)
    clean_source = {"workspace": str(extension), "entrypoint": "candidate.ts"}
    none_with_source = {
        **ALE_NONE,
        "harness": {**ALE_NONE["harness"], "source": clean_source},
    }
    with pytest.raises(SpecificationError, match="meta_harness only"):
        load_spec(none_with_source)


def test_source_scope_and_split_shapes_and_paths_fail_cleanly(tmp_path) -> None:
    extension = tmp_path / "extension"
    extension.mkdir()
    (extension / "candidate.ts").write_text("export default function (pi) {}\n")
    source = {"workspace": str(extension), "entrypoint": "candidate.ts"}
    for algorithm in ("sft", "grpo"):
        config = ale_model_arm(algorithm, checkpoint=tmp_path)
        config["harness"]["source"] = source
        with pytest.raises(SpecificationError, match="meta_harness only"):
            load_spec(config)
    config = mutate(
        ALE_NONE, benchmark={"train_problem_ids": "ahc027,ahc026", "heldout_problem_ids": []}
    )
    with pytest.raises(SpecificationError, match="must be a list"):
        load_spec(config)
    config = dict(ALE_NONE)
    config[1] = "x"
    config["zzz"] = "y"
    with pytest.raises(SpecificationError, match="Unknown top-level keys"):
        load_spec(config)
    config = mutate(ALE_NONE, model={"checkpoint_path": "check\0pt"})
    with pytest.raises(SpecificationError, match="cannot be resolved"):
        load_spec(config, base_dir=tmp_path)


def test_uninspectable_paths_and_bad_yaml_tags_fail_cleanly(tmp_path) -> None:
    import os

    denied = tmp_path / "denied"
    denied.mkdir(mode=0o000)
    try:
        config = ale_model_arm("sft", checkpoint=denied / "checkpoint")
        with pytest.raises(SpecificationError, match="cannot be inspected"):
            load_spec(config)
    finally:
        os.chmod(denied, 0o755)
    long_name = "c" * 300
    config = ale_model_arm("sft", checkpoint=tmp_path / long_name)
    with pytest.raises(SpecificationError, match="cannot be inspected"):
        load_spec(config)
    tagged = tmp_path / "tagged.yaml"
    tagged.write_text("max_trials: !!int four\n")
    from alphahebe.workflows.baselines.config import read_yaml

    with pytest.raises(SpecificationError, match="invalid explicit tag or value"):
        read_yaml(tagged)


def test_task_ids_names_the_unsupported_hle_family() -> None:
    config = mutate(
        ALE_NONE,
        benchmark={"name": "hle_verified", "config": {"max_tasks": 4}},
    )
    with pytest.raises(SpecificationError, match="HLE-Verified"):
        task_ids(load_spec(config), "promotion")


def test_optimizer_block_rejected_on_non_optimization_arms() -> None:
    config = mutate(ALE_NONE, algorithm={"name": "none", "optimizer": {"steps": 5}})
    with pytest.raises(SpecificationError, match="silently ignore"):
        load_spec(config)
    sft = ale_model_arm("sft", checkpoint=Path(TRAINER_PYTHON))
    sft["algorithm"]["optimizer"] = {"iterations": 9}
    with pytest.raises(SpecificationError, match="silently ignore"):
        load_spec(sft)


def test_read_yaml_wraps_file_and_yaml_failures(tmp_path) -> None:
    from alphahebe.workflows.baselines.config import read_yaml

    with pytest.raises(SpecificationError, match="cannot be read"):
        read_yaml(tmp_path / "absent.yaml")
    with pytest.raises(SpecificationError, match="cannot be read"):
        read_yaml(tmp_path)
    broken = tmp_path / "broken.yaml"
    broken.write_text("max_trials: !!int\n")
    with pytest.raises(SpecificationError, match="invalid explicit tag or value"):
        read_yaml(broken)
    syntax = tmp_path / "syntax.yaml"
    syntax.write_text("algorithm: [unclosed\n")
    with pytest.raises(SpecificationError, match="not valid YAML"):
        read_yaml(syntax)


def test_read_yaml_wraps_decode_and_recursion_failures(tmp_path) -> None:
    from alphahebe.workflows.baselines.config import read_yaml

    binary = tmp_path / "binary.yaml"
    binary.write_bytes(b"run_id: ok\n\xff\xfe")
    with pytest.raises(SpecificationError, match="cannot be read"):
        read_yaml(binary)
    deep = tmp_path / "deep.yaml"
    deep.write_text("[" * 1000 + "]" * 1000 + "\n")
    with pytest.raises(SpecificationError, match="too deeply nested"):
        read_yaml(deep)


def test_proposer_scope_follows_the_arm() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1}},
        proposer={"model": "gpt-5.6", "api_base": "http://127.0.0.1:8000/v1"},
    )
    assert load_spec(config).proposer.model == "gpt-5.6"
    with pytest.raises(SpecificationError, match="silently ignore"):
        load_spec(mutate(ALE_NONE, proposer={"model": "gpt-5.6"}))
    hle = mutate(
        ALE_NONE,
        benchmark={"name": "hle_verified", "config": {"max_tasks": 4}},
        proposer={"model": "gpt-5-mini", "api_key_env": "JUDGE_KEY"},
    )
    with pytest.raises(SpecificationError, match="judge_model"):
        load_spec(hle)
    hle["proposer"] = {"api_key_env": "JUDGE_KEY"}
    assert load_spec(hle).proposer.api_key_env == "JUDGE_KEY"


def test_unread_proposer_keys_and_optimizer_value_types_are_rejected() -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": 1}},
        proposer={
            "model": "gpt-5.6",
            "api_base": "http://127.0.0.1:8000/v1",
            "timeout_seconds": 900,
        },
    )
    with pytest.raises(SpecificationError, match="are not read by 'gepa'"):
        load_spec(config)
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": "3"}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="steps must be"):
        load_spec(config)
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"engine": None}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="engine must be"):
        load_spec(config)


def test_per_arm_consumption_matrix_is_enforced(tmp_path) -> None:
    config = mutate(ALE_NONE, benchmark={"train_problem_ids": ["ahc027"]})
    with pytest.raises(SpecificationError, match="full frozen inventory"):
        load_spec(config)
    config = mutate(ALE_NONE, model={"checkpoint_path": str(tmp_path)})
    with pytest.raises(SpecificationError, match="deployed endpoint model"):
        load_spec(config)
    config = mutate(ALE_NONE, max_trials=5)
    with pytest.raises(SpecificationError, match="max_trials applies"):
        load_spec(config)
    config = ale_model_arm("sft", checkpoint=tmp_path)
    config["harness"]["image"] = "sha256:" + "0" * 64
    with pytest.raises(SpecificationError, match="training.harness_config"):
        load_spec(config)
    config = ale_model_arm("sft", checkpoint=tmp_path)
    config["model"]["api_base_env"] = "OPENAI_BASE_URL"
    with pytest.raises(SpecificationError, match="own the model endpoint"):
        load_spec(config)


def test_present_but_null_steps_and_iterations_are_rejected(tmp_path) -> None:
    config = mutate(
        ALE_NONE,
        algorithm={"name": "gepa", "optimizer": {"steps": None}},
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="steps must be"):
        load_spec(config)
    (tmp_path / "candidate.ts").write_text("export default function (pi) {}\n")
    config = mutate(
        ALE_NONE,
        harness={"source": {"workspace": str(tmp_path), "entrypoint": "candidate.ts"}},
        algorithm={
            "name": "meta_harness",
            "optimizer": {"objective": "Improve.", "iterations": None},
        },
        proposer={"model": "gpt-5.6"},
    )
    with pytest.raises(SpecificationError, match="iterations must be"):
        load_spec(config)


def test_matrix_guards_are_presence_based_for_nulls(tmp_path) -> None:
    for mutation, message in (
        ({"model": {"checkpoint_path": None}}, "deployed endpoint model"),
        ({"benchmark": {"train_problem_ids": None}}, "full frozen inventory"),
    ):
        config = mutate(ALE_NONE, **mutation)
        with pytest.raises(SpecificationError, match=message):
            load_spec(config)
    config = ale_model_arm("sft", checkpoint=tmp_path)
    config["harness"]["image"] = None
    with pytest.raises(SpecificationError, match="training.harness_config"):
        load_spec(config)
    config = ale_model_arm("sft", checkpoint=tmp_path)
    config["harness"]["version"] = "v9"
    with pytest.raises(SpecificationError, match="training.harness_config"):
        load_spec(config)
    config = ale_model_arm("grpo", checkpoint=tmp_path)
    config["training"]["selection"] = None
    with pytest.raises(SpecificationError, match="sft only"):
        load_spec(config)
    config = mutate(ALE_NONE, harness={"source": None})
    with pytest.raises(SpecificationError, match="meta_harness only"):
        load_spec(config)


def test_optimization_arms_label_their_repository_runs() -> None:
    config = {
        **ALE_NONE,
        "harness": {"name": "pi", "image": "sha256:" + "0" * 64},
        "model": {
            "name": ALE_NONE["model"]["name"],
            "api_base": "http://127.0.0.1:8000/v1",
        },
        "algorithm": {"name": "gepa", "optimizer": {"steps": 1}},
        "proposer": {"model": "gpt-5.6", "api_base": "http://127.0.0.1:8000/v1"},
        "run_id": "my-gepa-label",
    }
    from alphahebe.workflows.baselines.runner import _optimize_config

    assert _optimize_config(load_spec(config))["run_id"] == "my-gepa-label"


def test_path_resolution_preserves_virtualenv_symlinks(tmp_path) -> None:
    """A configured interpreter keeps its symlinked virtualenv form.

    Resolving ``venv/bin/python`` to the base interpreter would silently
    discard the virtualenv's installed packages.
    """
    from alphahebe.workflows.baselines.config import _resolve_path

    target = tmp_path / "base-python"
    target.write_text("#!/bin/sh\n")
    target.chmod(0o755)
    (tmp_path / "venv-bin").mkdir()
    interpreter = tmp_path / "venv-bin" / "python"
    interpreter.symlink_to(target)
    for configured in ("venv-bin/python", str(interpreter)):
        resolved = _resolve_path(configured, tmp_path)
        assert Path(resolved) == interpreter


def test_spec_keeps_the_symlinked_training_python(tmp_path, checkpoint) -> None:
    (tmp_path / "venv-bin").mkdir()
    target = tmp_path / "base-python"
    target.write_text("#!/bin/sh\n")
    target.chmod(0o755)
    interpreter = tmp_path / "venv-bin" / "python"
    interpreter.symlink_to(target)
    config = ale_model_arm("sft", checkpoint=checkpoint, python=str(interpreter))
    spec = load_spec(config, base_dir=tmp_path)
    assert Path(spec.training.python) == interpreter


def test_yaml_accepts_overrides_in_reused_merge_anchors(tmp_path) -> None:
    """flatten_mapping mutates merge nodes in place; a reused anchor carrying a
    legal explicit-over-merge override must not be rescanned as a duplicate."""
    document = (
        "harness:\n"
        "  name: pi\n"
        "  config:\n"
        "    <<: &overrides\n"
        "      <<: &defaults\n"
        "        timeout: 60\n"
        "      timeout: 120\n"
        "model:\n"
        "  name: Qwen\n"
        "benchmark:\n"
        "  name: hle_verified\n"
        "  scorer_config: *overrides\n"
        "algorithm:\n"
        "  name: none\n"
    )
    path = tmp_path / "reused-merge.yaml"
    path.write_text(document)
    loaded = read_yaml(path)
    assert loaded["harness"]["config"] == {"timeout": 120}
    assert loaded["benchmark"]["scorer_config"] == {"timeout": 120}


def test_yaml_accepts_anchor_used_as_value_then_merge(tmp_path) -> None:
    document = (
        "base: &block\n"
        "  <<: &inner\n"
        "    x: 1\n"
        "  x: 5\n"
        "one:\n"
        "  wrapped: *block\n"
        "two:\n"
        "  <<: *block\n"
    )
    path = tmp_path / "value-then-merge.yaml"
    path.write_text(document)
    loaded = read_yaml(path)
    assert loaded["base"] == {"x": 5}
    assert loaded["one"]["wrapped"] == {"x": 5}
    assert loaded["two"] == {"x": 5}


def test_yaml_nested_merges_keep_sequence_and_local_precedence(tmp_path) -> None:
    path = tmp_path / "precedence.yaml"
    path.write_text(
        "defaults: &defaults {x: 1, y: 2}\n"
        "first: &first {<<: *defaults, x: 5}\n"
        "second: &second {x: 9, y: 8, z: 7}\n"
        "first_wins: {<<: [*first, *second]}\n"
        "explicit_wins: {<<: [*first, *second], y: 6}\n"
        "empty_merge: {<<: [], x: 1}\n"
    )

    loaded = read_yaml(path)

    assert loaded["first_wins"] == {"x": 5, "y": 2, "z": 7}
    assert loaded["explicit_wins"] == {"x": 5, "y": 6, "z": 7}
    assert loaded["empty_merge"] == {"x": 1}


@pytest.mark.parametrize("merge_value", ["42", "[{x: 1}, 42]"])
def test_yaml_rejects_nonmapping_merge_sources(tmp_path, merge_value) -> None:
    path = tmp_path / "invalid-merge.yaml"
    path.write_text(f"configuration: {{<<: {merge_value}, x: 5}}\n")

    with pytest.raises(SpecificationError, match="expected a mapping for merging"):
        read_yaml(path)


def test_dead_num_samples_copy_in_benchmark_config_is_rejected() -> None:
    """benchmark.config.num_samples is consumed by nothing; the structured
    benchmark.num_samples governs sampling and coverage derivation."""
    config = mutate(ALE_NONE, benchmark={"config": {"num_samples": 2}})
    with pytest.raises(SpecificationError, match="not consumed"):
        load_spec(config)


def test_evox_rejects_a_dead_max_tasks_key(tmp_path) -> None:
    config = mutate(
        ALE_NONE,
        benchmark={
            "name": "evox_problems",
            "config": {
                "repository_path": str(tmp_path),
                "revision": "r" * 40,
                "problems": [{"id": "p1", "path": "benchmarks/math/p1", "mode": "train"}],
            },
        },
    )
    config["benchmark"]["config"]["max_tasks"] = 1
    with pytest.raises(SpecificationError, match="does not consume"):
        load_spec(config, base_dir=tmp_path)


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_deepseek_training_requires_matching_native_harness(checkpoint, algorithm):
    config = ale_model_arm(
        algorithm,
        checkpoint=checkpoint,
        harness="hebe_deepseek",
        harness_config={"image": "sha256:" + "d" * 64, "inference_python": sys.executable},
    )
    config["harness"]["name"] = "deepseek_harness"
    assert load_spec(config).training.harness == "hebe_deepseek"
    config["harness"]["name"] = "pi"
    with pytest.raises(SpecificationError, match="harness.name=deepseek_harness"):
        load_spec(config)


def test_structured_chat_settings_and_codex_default(tmp_path, monkeypatch):
    from alphahebe.workflows.baselines import runner

    (tmp_path / "candidate.ts").write_text("export default function(pi) {}")
    config = mutate(
        ALE_NONE,
        harness={
            "image": "sha256:" + "d" * 64,
            "source": {"workspace": str(tmp_path), "entrypoint": "candidate.ts"},
        },
        algorithm={
            "name": "meta_harness",
            "optimizer": {"objective": "Improve", "proposer": {"kind": "structured_chat"}},
        },
        proposer={"model": "local-qwen", "api_base": "http://localhost/v1", "max_tokens": 8192},
    )
    monkeypatch.setattr(runner, "_source_revision", lambda *_: "a" * 40)
    monkeypatch.setenv("PI_HARNESS_IMAGE", "sha256:" + "d" * 64)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/v1")
    # Use one explicit image source, as required by the existing config contract.
    config["harness"].pop("image_env", None)
    result = runner._optimize_config(load_spec(config))["optimizer"]["proposer"]
    assert result["kind"] == "structured_chat" and result["max_tokens"] == 8192
    config["algorithm"]["optimizer"]["proposer"]["enable_thinking"] = False
    result = runner._optimize_config(load_spec(config))["optimizer"]["proposer"]
    assert result["enable_thinking"] is False
    config["algorithm"]["optimizer"]["proposer"]["auth_file"] = "/tmp/auth.json"
    with pytest.raises(SpecificationError, match="not supported"):
        load_spec(config)
    config["algorithm"]["optimizer"].pop("proposer")
    config["proposer"].pop("max_tokens")
    result = runner._optimize_config(load_spec(config))["optimizer"]["proposer"]
    assert "kind" not in result


def test_pi_proposer_delivery_config_reaches_unified_entrypoint(tmp_path, monkeypatch):
    from alphahebe.workflows.baselines import runner

    (tmp_path / "candidate.ts").write_text("export default function(pi) {}")
    settings = {
        "kind": "pi",
        "delivery_retries": 1,
        "runtime": {
            "provider": "openai",
            "model": "fixture",
            "base_url": "http://localhost/v1",
            "api_key_env": "OPENAI_API_KEY",
            "max_model_calls": 20,
            "auto_compaction": True,
            "verify_context_tokens": True,
            "context_window": 131072,
            "max_tokens": 81920,
            "compaction_reserve_tokens": 81920,
        },
    }
    config = mutate(
        ALE_NONE,
        harness={
            "image": "sha256:" + "d" * 64,
            "source": {"workspace": str(tmp_path), "entrypoint": "candidate.ts"},
        },
        algorithm={
            "name": "meta_harness",
            "optimizer": {
                "objective": "Improve",
                "proposer": settings,
            },
        },
        proposer={"model": "fixture"},
    )
    config["harness"].pop("image_env", None)
    config["model"]["api_base"] = "http://localhost/v1"
    config["model"].pop("api_base_env", None)
    monkeypatch.setattr(runner, "_source_revision", lambda *_: "a" * 40)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    result = runner._optimize_config(load_spec(config))["optimizer"]["proposer"]
    assert result == settings
    for invalid in (True, -1, 20, "1"):
        settings["delivery_retries"] = invalid
        with pytest.raises(SpecificationError, match="delivery_retries"):
            load_spec(config)


def test_process_material_does_not_require_a_container_image(monkeypatch, tmp_path):
    from alphahebe.workflows.baselines import runner

    config = json.loads(json.dumps(ALE_NONE))
    config["harness"].pop("image_env")
    config["harness"]["config"].update(
        runtime="process", pi_bin=sys.executable, process_root=str(tmp_path)
    )
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:12345/v1")
    monkeypatch.setattr(
        runner, "_image_id", lambda spec: pytest.fail("process mode resolved a container image")
    )
    material = runner._agent_material(load_spec(config))
    assert material["config"]["runtime"] == "process"
    assert "image" not in material["config"]


def test_process_spec_rejects_a_second_container_authority():
    config = json.loads(json.dumps(ALE_NONE))
    config["harness"]["config"]["runtime"] = "process"
    with pytest.raises(SpecificationError, match="process runtime excludes"):
        load_spec(config)


def test_codapo_arm_binds_explicit_options_and_paired_budget(checkpoint):
    config = ale_model_arm("codapo", checkpoint, codapo={"percentile": 0.5, "repeat_count": 2})
    assert load_spec(config).resolved()["training"]["codapo"] == {
        "percentile": 0.5,
        "repeat_count": 2,
        "weight_offset": 0.1,
    }
    config["training"]["total_steps"] = 3
    with pytest.raises(SpecificationError, match="even total_steps"):
        load_spec(config)
    del config["training"]["codapo"]
    config["training"]["total_steps"] = 2
    with pytest.raises(SpecificationError, match="requires training.codapo"):
        load_spec(config)


def test_distributed_training_config_roundtrips_without_changing_local_identity(checkpoint):
    config = ale_model_arm("grpo", checkpoint, micro_batch_size=1)
    local = load_spec(config)
    assert "distributed" not in local.resolved()["training"]
    config["training"]["distributed"] = {
        "nodes": ["10.0.0.1", "10.0.0.2"],
        "gpus_per_node": 1,
        "shared_root": str(checkpoint.parent),
        "ray_address": "10.0.0.10:6379",
        "communication_env": {"NCCL_IB_DISABLE": "1"},
    }
    spec = load_spec(config)
    assert spec.resolved()["training"]["distributed"] == spec.training.distributed
    assert spec.training.distributed["nodes"] == ["10.0.0.1", "10.0.0.2"]
    assert spec.training.distributed["ray_address"] == "10.0.0.10:6379"
    config["training"]["distributed"]["gpus_per_node"] = 0
    with pytest.raises(SpecificationError, match="training.distributed"):
        load_spec(config)

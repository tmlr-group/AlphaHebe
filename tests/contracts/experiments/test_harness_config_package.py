"""Shared issue-38/39 templates stay aligned without launching experiments."""

from pathlib import Path

import pytest

from alphahebe.workflows.baselines.config import load_spec, read_yaml

PACKAGE = Path(__file__).resolve().parents[3] / "examples"
REVISION_CONFIG = PACKAGE / "ale_bench" / "pi_ale_revisions.yaml"
CONFIGS = sorted(
    path
    for folder in (
        "ale_bench",
        "skydiscover_math_optimization/circle_packing/configs",
        "skydiscover_math_optimization/third_autocorr_ineq/configs",
    )
    for path in (PACKAGE / folder).rglob("*.yaml")
    if path.parent.name != "manifests" and path != REVISION_CONFIG
)
MODEL = "Qwen/Qwen3.8-27B"


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_harness_config_loads_with_matching_target_and_proposer(config_path, tmp_path):
    config = read_yaml(config_path)
    if config["benchmark"]["name"] == "evox_problems":
        # Satisfy only the documented local-checkout prerequisite. This does not
        # claim the original evaluator is installed or executable.
        config["benchmark"]["config"]["repository_path"] = str(tmp_path)
    spec = load_spec(config, base_dir=config_path.parent)
    assert spec.model.name == MODEL
    assert spec.proposer.model == MODEL
    assert spec.run_id.startswith("pi-qwen3-8-27b-")


def test_harness_package_inventory_and_run_ids_are_distinct():
    assert len(CONFIGS) == 26
    run_ids = [read_yaml(path)["run_id"] for path in CONFIGS]
    assert len(set(run_ids)) == len(run_ids)


def test_ale_revision_recipe_sets_its_own_round_budget(tmp_path):
    config = read_yaml(REVISION_CONFIG)
    assert config["benchmark"]["ale_feedback"]["rounds"] == 5
    assert (REVISION_CONFIG.parent / config["harness"]["source"]["workspace"]).resolve() == (
        PACKAGE.parent / ".runtime" / "baseline"
    )
    (tmp_path / "candidate.ts").write_text("export default function () {}\n")
    config["harness"]["source"]["workspace"] = str(tmp_path)
    config["benchmark"]["ale_feedback"]["rounds"] = 3
    spec = load_spec(config, base_dir=REVISION_CONFIG.parent)
    assert spec.benchmark.ale_feedback == {"rounds": 3, "parallel_judges": 1}


def test_protocol_manifests_match_model_and_preserve_comparison_population():
    ale = read_yaml(PACKAGE / "ale_bench" / "manifests" / "ale_protocol.yaml")
    scientific = read_yaml(
        PACKAGE / "skydiscover_math_optimization" / "manifests" / "sky_discover_protocol.yaml"
    )
    assert ale["target_model"] == scientific["target_model"] == MODEL
    assert ale["problems"] == [
        "ahc008",
        "ahc011",
        "ahc015",
        "ahc016",
        "ahc024",
        "ahc025",
        "ahc026",
        "ahc027",
        "ahc039",
        "ahc046",
    ]
    assert ale["search"]["seeds"] == [1, 2, 3]
    for manifest in (ale, scientific):
        assert manifest["search"]["repeats_per_problem"] == 3
        assert manifest["promotion"]["repeats_per_candidate"] == 3
    assert scientific["search"]["problems"] == ["circle_packing"]
    assert scientific["promotion"]["problems"] == ["third_autocorr_ineq"]
    assert scientific["promotion"]["claim"] == "cross_task_transfer"

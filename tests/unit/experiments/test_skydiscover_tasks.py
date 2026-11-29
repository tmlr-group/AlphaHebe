from __future__ import annotations

import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from alphahebe.integrations.diana.benchmarks.evox import resolve_catalog_task

spec = spec_from_file_location(
    "hebe_test_skydiscover_catalog",
    Path(__file__).resolve().parents[3] / "scripts/skydiscover_catalog.py",
)
skydiscover_tasks = module_from_spec(spec)
spec.loader.exec_module(skydiscover_tasks)


def test_static_catalog_preserves_variants_and_plain_prompt_assets(tmp_path, monkeypatch):
    assets = {
        "math/hexagon_packing/11": ("initial_program.py", "evaluator.py"),
        "math/hexagon_packing/12": ("initial_program.py", "evaluator.py"),
        "prompt_optimization/hotpot_qa": ("initial_prompt.txt", "config_evox.yaml", "evaluator.py"),
        "image_gen/sky_festival": ("config.yaml", "evaluator.py"),
        "kernelbench": ("resolver.py", "evaluator.py"),
    }
    for task, files in assets.items():
        path = tmp_path / "benchmarks" / task
        path.mkdir(parents=True)
        for name in files:
            (path / name).touch()
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "user.name=Test",
            "commit",
            "-qm",
            "Static SkyDiscover fixture",
        ],
    ):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    monkeypatch.setattr(skydiscover_tasks, "REVISION", revision)

    catalog = skydiscover_tasks.static_tasks(tmp_path)
    assert set(catalog) == set(assets) - {"kernelbench"}
    assert catalog["math/hexagon_packing/12"]["id"] == "hexagon_packing_12"
    benchmark = skydiscover_tasks.benchmark_for_task(tmp_path, "prompt_optimization/hotpot_qa")
    (problem,) = benchmark["config"]["problems"]
    assert problem["language"] == "text"
    assert problem["initial_program"].endswith("/initial_prompt.txt")
    assert problem["config"].endswith("/config_evox.yaml")

    (tmp_path / "untracked").touch()
    with pytest.raises(ValueError, match="must be clean"):
        skydiscover_tasks.static_tasks(tmp_path)


def test_arc_catalog_resolves_support_without_rewriting_split_label(tmp_path):
    task = {
        "arc_support_evaluator_file": "assets/support.py",
        "evaluator_env": {"ARC_TASK_FILE": "evaluation", "DATA_ROOT": "assets"},
        "mode_bindings": {"final_held_out": {"evaluator_env": {"ARC_TASK_FILE": "legacy.json"}}},
    }
    result = resolve_catalog_task(task, tmp_path)
    assert result["arc_support_evaluator_file"] == str(tmp_path / "assets" / "support.py")
    assert result["evaluator_env"]["DATA_ROOT"] == str(tmp_path / "assets")
    assert result["evaluator_env"]["ARC_TASK_FILE"] == "evaluation"
    assert result["mode_bindings"]["final_held_out"]["evaluator_env"]["ARC_TASK_FILE"] == str(
        tmp_path / "legacy.json"
    )

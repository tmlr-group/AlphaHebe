from __future__ import annotations

import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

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


@pytest.mark.parametrize("command", ["validate", "run"])
@pytest.mark.parametrize("measurement_kind", ["benchmark", "search"])
def test_missing_selected_scorer_stops_before_execution(
    tmp_path, monkeypatch, capsys, command, measurement_kind
):
    # Both a Python verifier and the upstream container wrapper exist. Diana's
    # actual selection, rather than the presence of evaluator.py, decides the prerequisite.
    root = tmp_path / "sky"
    problem = root / "benchmarks/math/circle_packing"
    container = problem / "evaluator"
    container.mkdir(parents=True)
    (problem / "initial_program.py").write_text("def run_packing(): pass\n")
    (problem / "evaluator.py").write_text("# Native verifier\n")
    (container / "Dockerfile").write_text("FROM scratch\n")
    (container / "evaluate.sh").write_text("#!/bin/sh\nexit 0\n")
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
            "Scorer fixture",
        ],
    ):
        subprocess.run(["git", *args], cwd=root, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    benchmark = {
        "name": "evox_problems",
        "config": {
            "repository_path": str(root),
            "revision": revision,
            "problems": [{"path": "benchmarks/math/circle_packing"}],
        },
    }
    monkeypatch.setattr(skydiscover_tasks.shutil, "which", lambda _: None)
    cli_spec = spec_from_file_location(
        "hebe_test_scorer_cli", Path(__file__).resolve().parents[3] / "scripts/run_baseline.py"
    )
    cli = module_from_spec(cli_spec)
    cli_spec.loader.exec_module(cli)
    monkeypatch.setattr(
        cli,
        "_compile",
        lambda _: SimpleNamespace(
            legacy=None,
            measurement=(
                {"benchmark": benchmark}
                if measurement_kind == "benchmark"
                else {
                    "search": {
                        "configuration": {
                            "benchmark_name": "evox_problems",
                            "benchmark_config": benchmark["config"],
                        }
                    }
                }
            ),
        ),
    )
    monkeypatch.setattr(cli, "_task_catalog", lambda: skydiscover_tasks)
    monkeypatch.setattr(cli, "prepare_plan", lambda *_: pytest.fail("Model setup must not start"))
    monkeypatch.setattr(cli, "run_plan", lambda *_, **__: pytest.fail("No model requests allowed"))
    assert (
        cli.main(
            [
                command,
                "--config",
                "unused",
                "--output",
                str(tmp_path / "out"),
                "--skydiscover-task",
                "math/circle_packing",
            ]
        )
        == 2
    )
    error = capsys.readouterr().err
    assert '"backend": "podman"' in error
    assert "podman machine start" in error


def test_podman_service_failure_has_actionable_diagnostic(monkeypatch):
    from alphadiana.benchmarks.skydiscover.problems import EvoXProblemsBenchmark

    monkeypatch.setattr(
        EvoXProblemsBenchmark,
        "load_tasks",
        lambda *_: [
            SimpleNamespace(task_id="circle", metadata={"repository_path": "/", "evaluator": "tmp"})
        ],
    )
    monkeypatch.setattr(skydiscover_tasks.shutil, "which", lambda _: "/usr/bin/podman")
    monkeypatch.setattr(
        skydiscover_tasks.subprocess,
        "run",
        lambda *_, **__: SimpleNamespace(returncode=125, stderr="Cannot connect to Podman"),
    )
    with pytest.raises(ValueError, match="installed but unavailable"):
        skydiscover_tasks.preflight_scorer({"name": "evox_problems", "config": {}})

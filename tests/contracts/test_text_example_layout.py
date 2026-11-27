"""Execute shell-only examples without dispatching a model, evaluator or optimizer."""

from __future__ import annotations

import json
import os
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MATH = ROOT / "examples/skydiscover_math_optimization"
SCRIPTS = sorted((ROOT / "examples").rglob("*.sh"))


def test_examples_contain_only_method_launchers():
    files = [p for p in (ROOT / "examples").rglob("*") if p.is_file()]
    assert len(files) == 17
    assert all(p.suffix == ".sh" and p.name.startswith("run_") for p in files)
    assert {p.name for p in (ROOT / "examples").iterdir()} == {
        "ale_bench",
        "skydiscover_math_optimization",
    }
    assert {p.name for p in MATH.iterdir()} == {
        "circle_packing",
        "third_autocorr_ineq",
        "sums_diffs_finite_sets",
    }


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_help_needs_no_provider_inputs_and_starts_no_python(script, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"SKYDISCOVER_ROOT", "ALE_TASK"}}
    env["PYTHON"] = "/nonexistent/no-model-may-start"
    result = subprocess.run(
        ["bash", str(script), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0
    assert "--config" in result.stdout and "baseline-unified.v1" in result.stdout


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
@pytest.mark.parametrize("command", ["validate", "run"])
def test_shell_binds_task_method_and_forwards_only_to_generic_cli(script, tmp_path, command):
    python = tmp_path / "python"
    python.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(python),
        "SKYDISCOVER_ROOT": "/caller/upstream",
        "ALE_TASK": "ahc027",
    }
    given = [
        "--config",
        "/caller/unified.yaml",
        "--output",
        "/caller/output",
        "--resume",
        "--set",
        "search.iterations=3",
    ]
    result = subprocess.run(
        ["bash", str(script), command, *given],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    args = json.loads(result.stdout)
    assert args[:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    assert args[3 : 3 + len(given)] == given
    assert "method=" + script.stem.removeprefix("run_") in args
    if script.is_relative_to(MATH):
        assert args[args.index("--skydiscover-task") + 1] == "math/" + script.parent.name
        assert args[args.index("--skydiscover-root") + 1] == "/caller/upstream"
    else:
        assert args[-2:] == ["--set", "measurement.benchmark.config.problem_ids=[ahc027]"]
        assert "measurement.benchmark.name=ale_bench" in args


@pytest.mark.parametrize("script", SCRIPTS)
def test_missing_task_binding_rejected_before_any_dispatch(script, tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in {"SKYDISCOVER_ROOT", "ALE_TASK"}}
    env["PYTHON"] = "/nonexistent/no-model-may-start"
    result = subprocess.run(
        ["bash", str(script), "validate", "--config", "x", "--output", "y"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert ("SKYDISCOVER_ROOT" if script.is_relative_to(MATH) else "ALE_TASK") in result.stderr


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_launchers_compile_caller_configuration(script, tmp_path, monkeypatch):
    """Exercise the real CLI compiler and adjacent catalog, without provider effects."""
    spec = spec_from_file_location("hebe_test_baseline_cli", ROOT / "scripts/run_baseline.py")
    cli = module_from_spec(spec)
    spec.loader.exec_module(cli)
    catalog = cli._task_catalog()
    upstream = tmp_path / "upstream"
    task = script.parent.name
    assets = upstream / "benchmarks/math" / task
    assets.mkdir(parents=True)
    (assets / "initial_program.py").write_text("seed = 0\n")
    (assets / "evaluator.py").write_text("# Not executed during compilation.\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", *args], cwd=upstream, check=True)
    catalog.REVISION = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=upstream,
        text=True,
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    method = script.stem.removeprefix("run_")
    template = ROOT / "tests/fixtures/legacy_examples/method_templates" / (method + ".yaml")
    config = tmp_path / "unified.yaml"
    config.write_text(template.read_text())
    python = tmp_path / "record-python"
    python.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    python.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(script),
            "validate",
            "--config",
            str(config),
            "--output",
            str(tmp_path / "out"),
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHON": str(python),
            "SKYDISCOVER_ROOT": str(upstream),
            "ALE_TASK": "ahc027",
        },
        check=True,
        capture_output=True,
        text=True,
    )
    argv = json.loads(result.stdout)
    overrides = [argv[i + 1] for i, value in enumerate(argv) if value == "--set"]
    math_task = "math/" + task if script.is_relative_to(MATH) else None
    plan = cli._compile(
        SimpleNamespace(
            config=config,
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=math_task,
            skydiscover_root=upstream if math_task else None,
            set_values=overrides,
        )
    )
    assert plan.method == method
    assert plan.mode == "optimization"
    assert plan.budgets.as_dict() == yaml.safe_load(template.read_text()).get("budgets", {})
    benchmark = plan.measurement["benchmark"]
    if math_task:
        assert benchmark["name"] == "evox_problems"
        assert benchmark["config"]["problems"][0]["path"] == "benchmarks/" + math_task
        assert benchmark["config"]["revision"] == catalog.REVISION
    else:
        assert benchmark["name"] == "ale_bench"
        assert benchmark["config"]["problem_ids"] == ["ahc027"]

"""Execute the real shell recipes and unified compiler without paid providers."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATH = ROOT / "examples/skydiscover_math_optimization"
SCRIPTS = sorted((ROOT / "examples").rglob("*.sh"))
FORMAL_SCRIPTS = [
    p
    for p in SCRIPTS
    if p.name == "run_meta_harness.sh"
    and (p.parent.name == "ale_bench" or p.is_relative_to(MATH))
    and p.parent.name != "sums_diffs_finite_sets"
]
EMBEDDED_SCRIPTS = [
    p
    for p in SCRIPTS
    if (p.parent.name == "ale_bench" or p.is_relative_to(MATH)) and p not in FORMAL_SCRIPTS
]


def load_cli():
    spec = spec_from_file_location("hebe_test_baseline_cli", ROOT / "scripts/run_baseline.py")
    cli = module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


@pytest.fixture(scope="module")
def upstream(tmp_path_factory):
    root = tmp_path_factory.mktemp("upstream")
    for name in ("circle_packing", "third_autocorr_ineq", "sums_diffs_finite_sets"):
        assets = root / "benchmarks/math" / name
        assets.mkdir(parents=True)
        (assets / "initial_program.py").write_text("seed = 0\n")
        (assets / "evaluator.py").write_text("# Never executed.\n")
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
        subprocess.run(["git", *args], cwd=root, check=True)
    return root


def capture(script, tmp_path, upstream, *arguments, **settings):
    python = tmp_path / "record-python"
    python.write_text(
        "#!/usr/bin/env python3\nimport json,sys\n"
        "print(json.dumps({'argv':sys.argv[1:],'recipe':sys.stdin.read()}))\n"
    )
    python.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(python),
        "SKYDISCOVER_ROOT": str(upstream),
        "AFLOW_ROOT": str(tmp_path / "aflow"),
        "WORK_ROOT": str(tmp_path / "work with spaces"),
        "OUTPUT": str(tmp_path / "output"),
        "ALE_TASK": "ahc027",
        **settings,
    }
    result = subprocess.run(
        ["bash", str(script), *arguments],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return json.loads(result.stdout)


def test_examples_contain_only_method_launchers():
    files = [p for p in (ROOT / "examples").rglob("*") if p.is_file()]
    assert len(files) == 45
    assert all(p.suffix == ".sh" and p.name.startswith("run_") for p in files)
    for path in files:
        text = path.read_text()
        assert "scripts/run_baseline.py" in text
        assert "schema: alphahebe.baseline-unified.v1" in text
        assert "_config.py" not in text
    assert not (ROOT / "scripts/meta_harness_config.py").exists()
    assert not (ROOT / "scripts/engineering_config.py").exists()
    assert not (ROOT / "scripts/proposer_config.py").exists()
    assert {p.name for p in (ROOT / "examples").iterdir()} == {
        "ale_bench",
        "skydiscover_math_optimization",
        "terminal-bench",
        "swe-bench",
    }
    assert len(list((ROOT / "examples").rglob("run_naive.sh"))) == 4


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: str(p.relative_to(ROOT / "examples")))
def test_help_needs_no_provider_inputs_and_starts_no_python(script, tmp_path):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"SKYDISCOVER_ROOT", "ALE_TASK", "AFLOW_ROOT"}
    }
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
    assert "No --config file is needed" in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "script", EMBEDDED_SCRIPTS, ids=lambda p: str(p.relative_to(ROOT / "examples"))
)
@pytest.mark.parametrize("command", ["validate", "run"])
def test_embedded_recipes_reach_real_compiler(script, tmp_path, upstream, monkeypatch, command):
    captured = capture(
        script,
        tmp_path,
        upstream,
        command,
        "--set",
        "measurement.benchmark.num_samples=2",
        MAX_TOKENS="4096",
    )
    argv = captured["argv"]
    assert argv[:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    assert argv[argv.index("--config") + 1] == "-"
    assert not list(tmp_path.rglob("*.yaml"))
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    monkeypatch.chdir(tmp_path)
    math_task = next(
        (argv[index + 1] for index, value in enumerate(argv) if value == "--skydiscover-task"),
        None,
    )
    if script.is_relative_to(MATH) and math_task is None:
        math_task = (
            "math/circle_packing"
            if script.parent == MATH
            else "math/" + script.parent.name
        )
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=math_task,
            skydiscover_root=upstream if math_task else None,
            set_values=[argv[i + 1] for i, value in enumerate(argv) if value == "--set"],
        )
    )
    method = script.stem.removeprefix("run_")
    planned_method = "none" if method in {"naive", "fixed_opencode"} else method
    assert plan.method == planned_method
    if method == "fixed_opencode":
        assert plan.target["config"]["output_budget"] == "remaining_context"
        assert "max_tokens" not in plan.target["config"]
        assert plan.target["config"]["top_k"] == 20
        assert plan.target["config"]["temperature"] == 1.0
        assert plan.target["config"]["top_p"] == 0.95
        assert plan.target["config"]["enable_thinking"] is True
    else:
        assert plan.target["config"]["max_tokens"] == 4096
    assert plan.target["config"]["token_budget_notice"] is True
    assert plan.target["config"]["context_window"] == 131072
    benchmark = plan.measurement["benchmark"]
    assert benchmark["num_samples"] == 2
    if math_task:
        assert benchmark["config"]["problems"][0]["path"] == "benchmarks/" + math_task
    else:
        assert benchmark["config"]["problem_ids"] == ["ahc027"]
    if method == "aflow":
        assert plan.optimizer["mutable_paths"] == [["config", "pi_workflow"]]
        assert set(plan.artifact["workflow"]) == {"draft_guidance", "steps"}
    if method == "meta_harness":
        workspace = Path(plan.artifact["source"]["workspace"])
        assert plan.artifact["edit_route"] == "vanilla"
        assert plan.artifact["source"]["entrypoint"] == "harness.json"
        assert plan.artifact["source"]["edit_scope"] == "full_harness"
        assert {"harness.json", "system.md", "extension.ts"} <= {
            p.name for p in workspace.iterdir()
        }
        assert not (workspace / "candidate.ts").exists()
        assert subprocess.check_output(["git", "status", "--porcelain"], cwd=workspace) == b""
    elif method not in {"naive", "fixed_opencode"}:
        assert plan.artifact["edit_route"] == "vanilla"
    if method == "naive":
        assert argv[argv.index("--solution-rounds") + 1] == "18"
        assert not plan.optimizer and not plan.internal_models and not plan.budgets.as_dict()


@pytest.mark.parametrize(
    "script",
    [
        ROOT / "examples/ale_bench/run_fixed_opencode.sh",
        ROOT / "examples/skydiscover_math_optimization/run_fixed_opencode.sh",
    ],
)
def test_fixed_opencode_second_model_does_not_inherit_qwen_sampling(
    script, tmp_path, upstream, monkeypatch
):
    captured = capture(script, tmp_path, upstream, "validate", MODEL="gpt-6-luna")
    argv = captured["argv"]
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    monkeypatch.chdir(tmp_path)
    math_task = next(
        (argv[index + 1] for index, value in enumerate(argv) if value == "--skydiscover-task"),
        None,
    )
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=math_task,
            skydiscover_root=upstream if math_task else None,
            set_values=[argv[i + 1] for i, value in enumerate(argv) if value == "--set"],
        )
    )
    assert plan.target["model"]["name"] == "gpt-6-luna"
    for key in ("temperature", "top_p", "top_k", "enable_thinking"):
        assert key not in plan.target["config"]


def test_fixed_opencode_math_requires_one_complete_source_block(
    tmp_path, upstream
):
    captured = capture(
        MATH / "run_fixed_opencode.sh",
        tmp_path,
        upstream,
        "validate",
    )
    recipe = captured["recipe"]
    assert "exactly one fenced Python code block" in recipe
    assert "no exploratory code blocks" in recipe
    assert "After the final tool call, stop analysis" in recipe
    assert "immediately and emit that code block" in recipe
    assert "Do not write <think>, prose, or another code block" in recipe
    assert "do not continue reasoning in the final response" in recipe
    assert "$$\\boxed" not in recipe


def test_ale_fixed_opencode_timeout_covers_all_feedback_rounds(
    tmp_path, upstream
):
    captured = capture(
        ROOT / "examples/ale_bench/run_fixed_opencode.sh",
        tmp_path,
        upstream,
        "validate",
        SOLVER_TIMEOUT="900",
    )
    assert "measurement.timeout_seconds=6300" in captured["argv"]

@pytest.mark.parametrize("script", [p for p in SCRIPTS if p.name == "run_naive.sh"])
def test_naive_can_select_fixed_apollo_pi(script, tmp_path, upstream):
    captured = capture(
        script,
        tmp_path,
        upstream,
        HARNESS_BACKEND="apollo_pi",
        APOLLO_PYTHON="/operator/apollo/bin/python",
        APOLLO_PACKAGE_SHA256="a" * 64,
        SOLUTION_ROUNDS="5",
    )
    args = captured["argv"]
    assert args[args.index("--apollo-python") + 1] == "/operator/apollo/bin/python"
    assert args[args.index("--apollo-package-sha256") + 1] == "a" * 64
    assert args[args.index("--solution-rounds") + 1] == "5"


def test_meta_example_refuses_to_rewrite_a_legacy_candidate_workspace(tmp_path, upstream):
    workspace = tmp_path / "existing-run"
    workspace.mkdir()
    source = workspace / "candidate.ts"
    source.write_text("// Existing experiment source, preserve exactly.\n")
    with pytest.raises(subprocess.CalledProcessError) as error:
        capture(
            MATH / "sums_diffs_finite_sets/run_meta_harness.sh",
            tmp_path,
            upstream,
            "validate",
            HARNESS_WORKSPACE=str(workspace),
        )
    assert error.value.returncode == 2
    assert "fresh vanilla harness workspace" in error.value.stderr
    assert source.read_text() == "// Existing experiment source, preserve exactly.\n"
    assert list(workspace.iterdir()) == [source]
    assert not (tmp_path / "output").exists()


def test_stdin_uses_the_same_strict_yaml_parser(monkeypatch):
    cli = load_cli()
    monkeypatch.setattr(sys, "stdin", io.StringIO("method: none\nmethod: gepa\n"))
    with pytest.raises(ValueError, match="repeats mapping key"):
        cli._load(Path("-"))


@pytest.mark.parametrize(
    "script",
    [
        p
        for p in EMBEDDED_SCRIPTS
        if p.is_relative_to(MATH) and p.name != "run_naive.sh" and p.parent != MATH
    ],
    ids=lambda p: str(p.relative_to(ROOT)),
)
@pytest.mark.parametrize("solution_start", ["original", "best"])
def test_math_launchers_forward_the_selected_solution_start(
    script, solution_start, tmp_path, upstream, monkeypatch
):
    captured = capture(
        script, tmp_path, upstream, "validate", SOLUTION_START=solution_start, SOLUTION_ROUNDS="3"
    )
    argv = captured["argv"]
    assert argv[:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), "validate"]
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    monkeypatch.chdir(tmp_path)
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=(
                "math/circle_packing"
                if script.parent == MATH
                else "math/" + script.parent.name
            ),
            skydiscover_root=upstream,
            set_values=[argv[i + 1] for i, value in enumerate(argv) if value == "--set"],
        )
    )
    assert plan.measurement["solution_start"] == solution_start
    assert plan.measurement["solution_rounds"] == 3

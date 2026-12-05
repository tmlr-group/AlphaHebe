"""Compile formal task scripts with explicit fixture assets, without model launch."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.workflows.baselines.dispatch import prepare_plan
from tests.contracts.test_text_example_layout import FORMAL_SCRIPTS, ROOT, load_cli


@pytest.fixture
def sky(tmp_path):
    root = tmp_path / "sky"
    tasks = [
        "circle_packing",
        "third_autocorr_ineq",
        "circle_packing_rect",
        "heilbronn_triangle",
        "heilbronn_convex/13",
        "minimizing_max_min_dist/2",
        "minimizing_max_min_dist/3",
        "signal_processing",
    ]
    for task in tasks:
        folder = root / "benchmarks/math" / task
        folder.mkdir(parents=True)
        (folder / "initial_program.py").write_text("score = 0\n")
        (folder / "evaluator.py").write_text("# Fixture, never executed.\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    return root


@pytest.mark.parametrize("script", FORMAL_SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
@pytest.mark.parametrize("command", ["validate", "run"])
@pytest.mark.parametrize("proposer_kind", ["codex", "codex_remote"])
def test_formal_launchers_resolve_complete_budget(
    script, command, sky, tmp_path, monkeypatch, proposer_kind
):
    proxy = tmp_path / "python-proxy"
    proxy.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "if len(sys.argv) > 2 and sys.argv[2].endswith('/scripts/run_baseline.py'):\n"
        "    print(json.dumps({'argv':sys.argv[1:],'recipe':sys.stdin.read()}))\n"
        "else:\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    proxy.chmod(0o755)
    descriptor = tmp_path / "bridge.json"
    descriptor.write_text(
        json.dumps(
            {
                "kind": "codex_remote",
                "model": "gpt-6.1-terra",
                "reasoning_effort": "medium",
                "max_model_calls": 32,
                "output_tokens": 65536,
                "output_budget_policy": "observe_then_reject",
                "bridge_url": "http://127.0.0.1:48999",
                "bridge_token_env": "CODEX_BRIDGE_TOKEN",
                "server_identity": "b" * 64,
            }
        )
    )
    env = {
        **os.environ,
        "PYTHON": str(proxy),
        "PI_IMAGE": "sha256:" + "a" * 64,
        "SKYDISCOVER_ROOT": str(sky),
        "OPENAI_BASE_URL": "https://solver.example/v1",
        "PROPOSER_KIND": proposer_kind,
        "CODEX_BRIDGE_CONFIG_JSON": str(descriptor),
        **(
            {"PROPOSER_BASE_URL": "https://responses.example/v1"}
            if proposer_kind == "codex"
            else {}
        ),
        "ALE_TASK": "ahc008",
        "FIXTURE_REVISION": subprocess.check_output(
            ["git", "-C", str(sky), "rev-parse", "HEAD"], text=True
        ).strip(),
        "SEED": "2",
        "OUTPUT": str(tmp_path / "output"),
        "HARNESS_WORKSPACE": str(tmp_path / "seed"),
    }
    completed = subprocess.run(
        ["bash", str(script), command],
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    captured = json.loads(completed.stdout)
    assert captured["argv"][:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = env["FIXTURE_REVISION"]
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=(
                None
                if script.parent.name == "ale_bench"
                else "math/"
                + script.parent.relative_to(
                    ROOT / "examples/skydiscover_math_optimization"
                ).as_posix()
            ),
            skydiscover_root=None if script.parent.name == "ale_bench" else sky,
            set_values=[
                captured["argv"][i + 1]
                for i, item in enumerate(captured["argv"])
                if item == "--set"
            ],
        )
    )
    route, config = prepare_plan(plan)
    assert plan.artifact["edit_route"] == "vanilla"
    assert plan.artifact["source"]["entrypoint"] == "harness.json"
    assert plan.artifact["source"]["edit_scope"] == "full_harness"
    assert route == "native" and config["acceptance"] == {"promotion": "disabled"}
    assert "promotion" not in config and "run_budget" not in config
    assert config["solution_start"] == "best"
    assert config["max_trials"] == 10 and config["optimizer"]["iterations"] == 9
    proposer = config["optimizer"]["proposer"]
    assert proposer["kind"] == proposer_kind and proposer["max_model_calls"] == 32
    assert proposer["output_tokens"] == 65536
    assert "context_window" not in proposer and "compact_at" not in proposer
    solver = config["artifact"]["agent"]["config"]
    assert solver["timeout"] is None and solver["context_window"] == 131072
    assert solver["network_isolation"] is True
    assert solver["token_budget_notice"] is True
    assert solver["runtime_settings"]["output_budget"] == "remaining_context"
    assert solver["runtime_settings"]["sampling"]["seed"] == 2
    cfg = config["search"]["configuration"]
    if script.parent.name == "ale_bench":
        assert cfg["ale_feedback"]["rounds"] == 3
        assert cfg["benchmark_config"]["lite_version"] is False
        assert cfg["scorer_config"]["public_num_seeds"] == 50
        assert cfg["scorer_config"]["submission_source"] == "workspace"
        assert solver["max_tool_calls"] == 32
    else:
        assert config["solution_rounds"] == 10 and solver["max_tool_calls"] == 16
        assert cfg["scorer_name"] == "evox_problems"
        assert cfg["task_retries"] == 0 and cfg["max_concurrent"] == 1
        assert cfg["benchmark_config"]["problems"][0]["mode"] == "train"
        assert cfg["benchmark_config"]["hebe_evaluator_timeout"] == (
            600 if script.parent.name == "third_autocorr_ineq" else 360
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("script", FORMAL_SCRIPTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_formal_example_does_not_infer_candidate_ts_from_legacy_scope(script, tmp_path):
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "PI_IMAGE": "sha256:" + "a" * 64,
        "OPENAI_BASE_URL": "https://solver.example/v1",
        "HARNESS_EDIT_SCOPE": "entrypoint",
        "HARNESS_WORKSPACE": str(tmp_path / "seed"),
        "OUTPUT": str(tmp_path / "output"),
    }
    env.pop("HARNESS_EDIT_ROUTE", None)
    result = subprocess.run(
        ["bash", str(script), "validate"],
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
    )
    assert result.returncode != 0
    assert "HARNESS_EDIT_ROUTE conflicts with HARNESS_EDIT_SCOPE" in result.stderr
    assert not (tmp_path / "seed").exists()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("scorer", "match the search benchmark and scorer"),
        ("promotion", "benchmark recipe or search-only envelope"),
        ("revision", "conflict with search benchmark_config.revision"),
        ("configuration", "configuration mapping"),
        ("benchmark_config", "benchmark_config must be a mapping"),
    ],
)
def test_catalog_binding_preserves_explicit_search_authority(sky, monkeypatch, mutation, message):
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "-C", str(sky), "rev-parse", "HEAD"], text=True
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    configuration = {
        "benchmark_name": "evox_problems",
        "scorer_name": "evox_problems",
        "benchmark_config": {},
    }
    raw = {"measurement": {"search_only": True, "search": {"configuration": configuration}}}
    if mutation == "scorer":
        configuration["scorer_name"] = "another-scorer"
    elif mutation == "promotion":
        raw["measurement"]["promotion"] = {}
    elif mutation == "revision":
        configuration["benchmark_config"]["revision"] = "wrong-revision"
    elif mutation == "configuration":
        raw["measurement"]["search"] = []
    else:
        configuration["benchmark_config"] = []
    monkeypatch.setattr(cli, "_load", lambda _: raw)
    with pytest.raises(ValueError, match=message):
        cli._compile(
            SimpleNamespace(
                config=Path("-"),
                harness=None,
                model=None,
                algorithm=None,
                benchmark=None,
                skydiscover_task="math/circle_packing",
                skydiscover_root=sky,
                set_values=[],
            )
        )

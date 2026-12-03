"""Exercise task launchers and compile their actual generated recipes."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.contracts.test_text_example_layout import EMBEDDED_SCRIPTS, MATH, capture, load_cli

ROOT = Path(__file__).resolve().parents[2]
pytest_plugins = ("tests.contracts.test_text_example_layout",)


@pytest.mark.parametrize(
    "directory,benchmark,counts,batch",
    [
        ("terminal-bench", "terminal_bench2", (18, 18, 53), 9),
        ("swe-bench", "swe_bench", (32, 32, 236), 16),
    ],
)
@pytest.mark.parametrize(
    "method",
    [
        "none",
        "meta_harness",
        "tthe_frozen",
        "skillopt",
        "gepa",
        "ahe",
        "autosaddler",
        "rrsi",
    ],
)
@pytest.mark.parametrize("command", ["validate", "run"])
@pytest.mark.parametrize("proposer_kind", ["codex", "codex_remote"])
def test_engineering_task_launcher_reaches_compiler(
    tmp_path, monkeypatch, directory, benchmark, counts, batch, method, command, proposer_kind
):
    files = {}
    for name, value in {
        "splits": {
            s: [f"{s}-{i}" for i in range(n)]
            for s, n in zip(("train", "validation", "test"), counts, strict=True)
        },
        "benchmark": {"dataset_revision": "fixture-pinned"},
        "solver": {"max_tokens": 4096},
    }.items():
        files[name] = tmp_path / (name + ".json")
        files[name].write_text(json.dumps(value))
    bridge = tmp_path / "bridge.json"
    bridge.write_text(
        json.dumps(
            {
                "kind": "codex_remote",
                "model": "gpt-6.1-terra",
                "reasoning_effort": "medium",
                "max_model_calls": 20,
                "output_tokens": 32768,
                "output_budget_policy": "observe_then_reject",
                "bridge_url": "http://127.0.0.1:48999",
                "bridge_token_env": "CODEX_BRIDGE_TOKEN",
                "server_identity": "b" * 64,
            }
        )
    )
    prompt = tmp_path / "prompt.txt"
    prompt.write_text('Initial solver instructions\nPreserve "quotes", colon: and $dollars.\n')
    # Execute inline asset reads, recording only the final common CLI invocation.
    # Compile that actual Bash recipe without launching a provider.
    proxy = tmp_path / "python-proxy"
    proxy.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "if len(sys.argv) > 2 and sys.argv[2].endswith('/scripts/run_baseline.py'):\n"
        "    print(json.dumps({'argv': sys.argv[1:], 'recipe': sys.stdin.read()}))\n"
        "else:\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
    )
    proxy.chmod(0o755)
    result = subprocess.run(
        [
            "bash",
            str(
                ROOT / "examples" / directory / f"run_{'fixed' if method == 'none' else method}.sh"
            ),
            command,
        ],
        env={
            **os.environ,
            "PYTHON": str(proxy),
            # A task/method entry point must not silently switch with ambient variables.
            "BENCHMARK": "wrong-benchmark",
            "METHOD": "wrong-method",
            "SPLITS_JSON": str(files["splits"]),
            "BENCHMARK_CONFIG_JSON": str(files["benchmark"]),
            "SOLVER_CONFIG_JSON": str(files["solver"]),
            "SYSTEM_PROMPT_FILE": str(prompt),
            "SOLVER_BASE_URL": "https://solver.example/v1",
            "SEED": "2",
            **(
                {
                    "PROPOSER_KIND": proposer_kind,
                    "CODEX_BRIDGE_CONFIG_JSON": str(bridge),
                    "PROPOSER_BASE_URL": "https://proposer.example/v1",
                }
                if method != "none"
                else {}
            ),
            "OUTPUT": str(tmp_path / "output"),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    captured = json.loads(result.stdout)
    if method != "none":
        assert yaml.safe_load(captured["recipe"])["artifact"]["edit_route"] == "vanilla"
    assert captured["argv"][:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    if directory == "terminal-bench" and method == "none":
        assert "target.config.seed=2" in captured["argv"]
    cli = load_cli()
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=None,
            skydiscover_root=None,
            set_values=[
                captured["argv"][i + 1]
                for i, item in enumerate(captured["argv"])
                if item == "--set"
            ],
        )
    )
    from alphahebe.workflows.baselines.dispatch import prepare_plan

    route, config = prepare_plan(plan)
    assert route == "engineering"
    assert config["method"] == method
    assert config["agent"]["name"] == (
        "terminus2_native" if benchmark == "terminal_bench2" else "mini_swe_agent"
    )
    assert config["candidate_slots"] == 6
    assert config["schedule"]["batch_size"] == batch
    assert config["schedule"]["epochs"] == 3
    assert config["agent"]["config"]["system_prompt"] == prompt.read_text()
    assert config["agent"]["config"]["token_budget_notice"] is True
    assert config["agent"]["config"]["context_window"] == 131072
    assert not (tmp_path / "output").exists()
    if method != "none":
        assert config["proposer"]["kind"] == proposer_kind
        assert config["proposer"]["max_model_calls"] == 20
        assert config["proposer"]["output_tokens"] == 32768
        assert "context_window" not in config["proposer"]
        assert "compact_at" not in config["proposer"]
    if method == "skillopt":
        expected_reviews = 6 if benchmark == "terminal_bench2" else 8
        assert config["skillopt_engine"] == {
            "execution_mode": "reference",
            "num_epochs": 3,
            "use_slow_update": True,
            "slow_update_samples": expected_reviews,
            "slow_update_gate_with_selection": True,
            "use_meta_skill": True,
        }


@pytest.mark.parametrize("script", [p for p in EMBEDDED_SCRIPTS if p.name == "run_meta_harness.sh"])
@pytest.mark.parametrize("command", ["validate", "run"])
def test_existing_task_launcher_selects_codex_proposer(
    tmp_path, upstream, monkeypatch, script, command
):
    captured = capture(
        script,
        tmp_path,
        upstream,
        command,
        PROPOSER_KIND="codex",
        PROPOSER_BASE_URL="https://proposer.example/v1",
    )
    argv = captured["argv"]
    assert argv[:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    assert argv[argv.index("--config") + 1] == "-"
    cli = load_cli()
    catalog = cli._task_catalog()
    catalog.REVISION = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    monkeypatch.setattr(cli, "_task_catalog", lambda: catalog)
    monkeypatch.setattr(sys, "stdin", io.StringIO(captured["recipe"]))
    monkeypatch.chdir(tmp_path)
    math_task = "math/" + script.parent.name if script.is_relative_to(MATH) else None
    plan = cli._compile(
        SimpleNamespace(
            config=Path("-"),
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=math_task,
            skydiscover_root=upstream if math_task else None,
            set_values=[argv[i + 1] for i, v in enumerate(argv) if v == "--set"],
        )
    )
    from alphahebe.workflows.baselines.dispatch import _proposer

    prepared = _proposer(plan.internal_models["proposer"], base_dir=plan.base_dir)
    assert plan.method == "meta_harness"
    assert plan.target["model"]["name"] == "qwen3.8-27b-fp8"
    assert prepared["kind"] == "codex"
    assert prepared["model"] == "gpt-6.1-terra"
    assert prepared["reasoning_effort"] == "medium"
    assert prepared["max_model_calls"] == 20
    assert prepared["output_tokens"] == 32768
    assert "context_window" not in prepared
    assert "compact_at" not in prepared
    assert Path(plan.artifact["source"]["workspace"]).is_dir()

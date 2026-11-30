"""Exercise RSI deployment wrappers and compile their actual generated recipes."""

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.contracts.test_text_example_layout import capture, load_cli

ROOT = Path(__file__).resolve().parents[2]
pytest_plugins = ("tests.contracts.test_text_example_layout",)


@pytest.mark.parametrize(
    "benchmark,counts,batch",
    [("terminal_bench2", (18, 18, 53), 9), ("swe_bench", (32, 32, 236), 16)],
)
@pytest.mark.parametrize("method", ["none", "meta_harness", "tthe_frozen"])
@pytest.mark.parametrize("command", ["validate", "run"])
def test_engineering_wrapper_reaches_compiler(
    tmp_path, monkeypatch, benchmark, counts, batch, method, command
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
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Initial solver instructions")
    # Execute the generator with Python; record the shared CLI instead of
    # launching a provider. The resulting recipe goes through its real compiler.
    proxy = tmp_path / "python-proxy"
    proxy.write_text(
        f"#!{sys.executable}\nimport json,os,sys\n"
        "if sys.argv[1].endswith('rsi_engineering_config.py'):\n"
        f"    os.execv({sys.executable!r}, [{sys.executable!r}, *sys.argv[1:]])\n"
        "print(json.dumps({'argv': sys.argv[1:], 'recipe': sys.stdin.read()}))\n"
    )
    proxy.chmod(0o755)
    result = subprocess.run(
        ["bash", str(ROOT / "examples/rsi/run_engineering.sh"), command],
        env={
            **os.environ,
            "PYTHON": str(proxy),
            "BENCHMARK": benchmark,
            "METHOD": method,
            "SPLITS_JSON": str(files["splits"]),
            "BENCHMARK_CONFIG_JSON": str(files["benchmark"]),
            "SOLVER_CONFIG_JSON": str(files["solver"]),
            "SYSTEM_PROMPT_FILE": str(prompt),
            "SOLVER_BASE_URL": "https://solver.example/v1",
            "PROPOSER_BASE_URL": "https://proposer.example/v1",
            "OUTPUT": str(tmp_path / "output"),
        },
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    captured = json.loads(result.stdout)
    assert captured["argv"][:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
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
            set_values=[],
        )
    )
    from alphahebe.workflows.baselines.dispatch import prepare_plan

    route, config = prepare_plan(plan)
    assert route == "engineering"
    assert config["method"] == method
    assert config["candidate_slots"] == 6
    assert config["schedule"]["batch_size"] == batch
    assert config["schedule"]["epochs"] == 3
    assert config["agent"]["config"]["system_prompt"] == prompt.read_text()
    assert not (tmp_path / "output").exists()
    if method != "none":
        assert config["proposer"]["max_model_calls"] == 20
        assert config["proposer"]["output_tokens"] == 32768
        assert "context_window" not in config["proposer"]
        assert "compact_at" not in config["proposer"]


@pytest.mark.parametrize("command", ["validate", "run"])
def test_meta_wrapper_preserves_existing_recipe_and_selects_study_proposer(
    tmp_path, upstream, monkeypatch, command
):
    initial = capture(
        ROOT / "examples/ale_bench/run_meta_harness.sh", tmp_path, upstream, "validate"
    )
    import yaml

    config = yaml.safe_load(initial["recipe"])
    config["internal_models"]["proposer"].update(context_window=131072, compact_at=98304)
    recipe = tmp_path / "existing.yaml"
    recipe.write_text(yaml.safe_dump(config))
    captured = capture(
        ROOT / "examples/rsi/run_meta_harness.sh",
        tmp_path,
        upstream,
        command,
        CONFIG=str(recipe),
        PROPOSER_BASE_URL="https://proposer.example/v1",
    )
    argv = captured["argv"]
    assert argv[:3] == ["-I", str(ROOT / "scripts/run_baseline.py"), command]
    assert argv[argv.index("--config") + 1] == str(recipe)
    cli = load_cli()
    monkeypatch.chdir(tmp_path)
    plan = cli._compile(
        SimpleNamespace(
            config=recipe,
            harness=None,
            model=None,
            algorithm=None,
            benchmark=None,
            skydiscover_task=None,
            skydiscover_root=None,
            set_values=[
                args[i + 1]
                for args in (initial["argv"], argv)
                for i, v in enumerate(args)
                if v == "--set"
            ],
        )
    )
    from alphahebe.workflows.baselines.dispatch import _proposer

    prepared = _proposer(plan.internal_models["proposer"], base_dir=plan.base_dir)
    assert plan.method == "meta_harness"
    assert prepared["model"] == "gpt-6.1-terra"
    assert prepared["output_tokens"] == 32768
    assert prepared["context_window"] is None
    assert prepared["compact_at"] is None
    assert Path(plan.artifact["source"]["workspace"]).is_dir()

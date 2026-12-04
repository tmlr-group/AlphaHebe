"""Real public provider validation rejects invalid targets before run effects."""

import subprocess
import sys

import pytest

from alphahebe.integrations.diana.runtime.native import validate_target_config
from alphahebe.workflows.baselines.dispatch import prepare_plan, run_plan
from alphahebe.workflows.baselines.unified import compile_config


def configuration(harness):
    return {
        "schema": "alphahebe.baseline-unified.v1",
        "method": "gepa",
        "mode": "optimization",
        "target": {
            "harness": harness,
            "runtime": "podman",
            "image": "sha256:" + "a" * 64,
            "model": {"name": "fixture", "api_base": "http://model.invalid/v1"},
            "config": {"max_tokens": 256},
        },
        "artifact": {"kind": "prompt", "prompt": "Solve carefully."},
        "internal_models": {
            "reflection": {"model": "reflector", "base_url": "http://model.invalid/v1"}
        },
        "measurement": {
            authority: {
                "configuration": {
                    "benchmark_name": "custom",
                    "scorer_name": "math",
                    "num_samples": 1,
                    "benchmark_config": {
                        "problems": [{"id": authority, "problem": authority, "answer": "2"}]
                    },
                }
            }
            for authority in ("search", "promotion")
        },
        "search": {"iterations": 1, "max_trials": 2},
        "budgets": {"output_tokens": 32},
        "run_budget": {"search_measurements": 2, "promotion_measurements": 2},
    }


@pytest.fixture
def no_run_effects(monkeypatch):
    from alphahebe.integrations.diana.optimization import optimize
    from alphahebe.runs.budget import RunBudgetLedger
    from alphahebe.workflows.baselines import dispatch

    def unexpected(*args, **kwargs):
        pytest.fail("Target preflight dispatched work, wrote records or reserved budget")

    monkeypatch.setattr(dispatch, "write_plan", unexpected)
    monkeypatch.setattr(optimize, "run", unexpected)
    monkeypatch.setattr(RunBudgetLedger, "reserve", unexpected)
    monkeypatch.setattr(subprocess, "Popen", unexpected)


@pytest.mark.parametrize("harness", ["pi", "deepseek_harness"])
def test_valid_native_target_preflights_final_budget_without_work(harness, no_run_effects):
    route, resolved = prepare_plan(compile_config(configuration(harness)))
    assert route == "native"
    assert resolved["artifact"]["agent"]["config"]["max_tokens"] == 32


@pytest.mark.parametrize(
    "harness,invalid,match",
    [
        ("pi", {"pi_executable": "/tmp/pi"}, "Unsupported.*fields"),
        ("deepseek_harness", {"ignored_typo": True}, "Unsupported.*fields"),
        ("pi", {"max_turns": 0}, "max_turns"),
        ("deepseek_harness", {"context_window": 4096}, "requires the openai-completions route"),
    ],
)
def test_invalid_native_target_rejects_before_run_effects(
    harness, invalid, match, tmp_path, no_run_effects
):
    raw = configuration(harness)
    raw["target"]["config"].update(invalid)
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match=match):
        run_plan(compile_config(raw), output)
    assert not output.exists()


@pytest.mark.parametrize(
    "harness,executable", [("pi", "pi_bin"), ("deepseek_harness", "dsh_python")]
)
def test_process_target_checks_local_prerequisites_before_run_effects(
    harness, executable, tmp_path, no_run_effects
):
    raw = configuration(harness)
    raw["target"].pop("image")
    raw["target"]["runtime"] = "process"
    raw["target"]["config"].update(
        {executable: sys.executable, "process_root": str(tmp_path / "missing")}
    )
    if harness == "deepseek_harness":
        raw["target"]["config"]["shell_mode"] = "subprocess"
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="owned local directory"):
        run_plan(compile_config(raw), output)
    assert not output.exists()


def test_opencode_requires_its_versioned_public_validator(monkeypatch):
    from alphadiana.harness import opencode

    from alphahebe.integrations.diana.runtime import native

    monkeypatch.setattr(
        native, "native_harness", lambda: pytest.fail("OpenCode is outside this public port")
    )
    monkeypatch.setattr(opencode, "OPENCODE_CONFIG_API_VERSION", 0, raising=False)
    with pytest.raises(RuntimeError, match="OpenCode configuration API version 1"):
        validate_target_config({"name": "opencode", "config": {}})


@pytest.mark.parametrize(
    "harness,entrypoint",
    [("pi", "solver.txt"), ("opencode", "solver.txt"), ("opencode", "solver.js")],
)
def test_meta_harness_uses_the_same_prompt_source_contract(tmp_path, harness, entrypoint):
    (tmp_path / entrypoint).write_text("Public fixture guidance")
    for argv in (
        ["init", "-q"],
        ["add", "--", entrypoint],
        [
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "user.name=Fixture",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(tmp_path), *argv], check=True)
    raw = configuration(harness)
    raw.update(
        method="meta_harness",
        artifact={
            "kind": "source",
            "source": {"workspace": str(tmp_path), "entrypoint": entrypoint},
        },
        optimizer={
            "objective": "Fixture",
            "proposer": {
                "kind": "structured_chat",
                "model": "fixture",
                "base_url": "http://model.invalid/v1",
            },
        },
    )
    for key in ("internal_models", "budgets", "run_budget"):
        raw.pop(key)
    if harness == "opencode":
        raw["target"].pop("image")
        raw["target"]["runtime"] = "process"
    if entrypoint.endswith(".js"):
        with pytest.raises(ValueError, match="OpenCode only accepts a text prompt source"):
            compile_config(raw)
    else:
        plan = compile_config(raw)
        mode, resolved = prepare_plan(plan)
        assert mode == "native"
        assert resolved["artifact"]["entrypoint"] == entrypoint
        assert resolved["artifact"]["agent"]["name"] == harness
        assert "candidate_system_prompt" not in resolved["artifact"]["agent"]["config"]

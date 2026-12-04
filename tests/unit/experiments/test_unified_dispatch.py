"""Observe the native consumer configuration, not just YAML acceptance."""

from __future__ import annotations

import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from alphahebe.workflows.baselines.dispatch import _budget, prepare_plan, run_plan
from alphahebe.workflows.baselines.unified import (
    BudgetLedger,
    BudgetSpec,
    UnifiedSpecificationError,
    compile_config,
)


@pytest.fixture(autouse=True)
def target_preflight(monkeypatch):
    """Composition tests inspect the public call; integration tests use Diana."""
    from alphahebe.integrations.diana.runtime import native

    calls = []

    def validate(config, *, harness):
        calls.append((harness, copy.deepcopy(config)))

    monkeypatch.setattr(native, "native_harness", lambda: SimpleNamespace(validate_config=validate))
    return calls


def native_config(method="textgrad"):
    envelopes = {}
    for authority, problem in (("search", "public task"), ("promotion", "private task")):
        envelopes[authority] = {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "math",
                "num_samples": 1,
                "benchmark_config": {
                    "problems": [{"id": authority, "problem": problem, "answer": "7"}]
                },
            }
        }
    return {
        "schema": "alphahebe.baseline-unified.v1",
        "method": method,
        "mode": "optimization",
        "target": {
            "harness": "pi",
            "runtime": "process",
            "model": {"name": "solver", "api_base": "http://127.0.0.1:18952/v1"},
            "config": {"max_tokens": 123, "pi_bin": "/tmp/pi"},
        },
        "artifact": {"kind": "prompt", "prompt": "Solve carefully."},
        "optimizer": {},
        "internal_models": {
            "reflection": {
                "model": "reflector",
                "base_url": "http://127.0.0.1:18952/v1",
                "max_tokens": 456,
            }
        },
        "measurement": envelopes,
        "search": {"iterations": 2, "max_trials": 8},
        "budgets": {
            "solver_calls": 3,
            "target_measurements": 4,
            "reflection_calls": 5,
            "wall_seconds": 60,
            "output_tokens": 789,
        },
    }


def test_native_target_and_reflection_reach_separate_consumers(target_preflight):
    route, config = prepare_plan(compile_config(native_config()))
    assert route == "native"
    assert config["artifact"] == {
        "kind": "configuration",
        "agent": {
            "name": "pi",
            "version": "model-deployment-v1",
            "config": {
                "model": "solver",
                "api_base": "http://127.0.0.1:18952/v1",
                "runtime": "process",
                "max_tokens": 123,
                "pi_bin": "/tmp/pi",
                "system_prompt": "Solve carefully.",
            },
        },
    }
    assert target_preflight == [("pi", config["artifact"]["agent"]["config"])]
    assert config["optimizer"]["reflection"]["model"] == "reflector"
    assert config["optimizer"]["reflection"]["max_tokens"] == 456
    assert config["optimizer"]["budget"] == {
        "task_calls": 3,
        "verify_calls": 4,
        "reflection_calls": 5,
        "wall_time_s": 60,
        "max_tokens": 789,
        "seed": 0,
    }
    assert config["optimizer"]["steps"] == 2
    assert (
        config["search"]["configuration"]["benchmark_config"]["problems"][0]["problem"]
        == "public task"
    )
    assert (
        config["promotion"]["configuration"]["benchmark_config"]["problems"][0]["problem"]
        == "private task"
    )


@pytest.mark.parametrize("method", ["gepa", "textgrad"])
def test_candidate_ts_prompt_route_uses_only_a_text_configuration_slot(method):
    raw = native_config(method)
    raw["artifact"].update(edit_route="candidate_ts", edit_scope="prompt")
    raw["target"]["config"]["system_prompt"] = "Immutable base."
    _, config = prepare_plan(compile_config(raw))
    material = config["artifact"]["agent"]
    assert material["name"] == "hebe_prompt_harness"
    assert material["config"]["prompt"] == "Solve carefully."
    assert material["config"]["settings"]["system_prompt"] == "Immutable base."
    assert material["config"]["settings"]["max_tokens"] == 123
    assert "alphahebe.integrations.diana.harnesses.prompt_harness" in config["search"]["imports"]


def test_skillopt_edits_a_skill_and_keeps_the_solver_base_prompt():
    raw = native_config("skillopt")
    raw["artifact"] = {
        "kind": "skill",
        "edit_route": "vanilla",
        "edit_scope": "skill",
        "skill": {"name": "solver-guidance", "instructions": "Review tool evidence."},
    }
    raw["target"]["config"]["system_prompt"] = "Immutable base."
    _, config = prepare_plan(compile_config(raw))
    material = config["artifact"]["agent"]
    assert material["name"] == "hebe_skill_harness"
    assert material["config"]["skill"]["instructions"] == "Review tool evidence."
    assert material["config"]["settings"]["system_prompt"] == "Immutable base."


def test_native_benchmark_sample_count_is_used_without_unified_override():
    raw = native_config("gepa")
    raw["measurement"] = {
        "benchmark": {"name": "ale_bench", "config": {"problem_ids": ["ahc027"]}, "num_samples": 3}
    }
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 3
    assert config["promotion"]["configuration"]["num_samples"] == 3


def test_native_benchmark_and_direct_envelopes_cannot_both_own_measurement():
    raw = native_config("gepa")
    raw["measurement"]["benchmark"] = {
        "name": "ale_bench",
        "config": {"problem_ids": ["ahc027"]},
    }
    with pytest.raises(ValueError, match="benchmark.*envelopes"):
        prepare_plan(compile_config(raw))


def test_native_per_envelope_samples_override_omitted_benchmark_count():
    raw = native_config("gepa")
    raw["measurement"] = {
        "benchmark": {"name": "ale_bench", "config": {"problem_ids": ["ahc027"]}},
        "search_samples": 2,
        "promotion_samples": 3,
    }
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 2
    assert config["promotion"]["configuration"]["num_samples"] == 3
    raw["measurement"]["benchmark"]["num_samples"] = 2
    with pytest.raises(ValueError, match="promotion_samples conflicts"):
        prepare_plan(compile_config(raw))


def test_native_direct_envelopes_supply_sampling_without_unified_override():
    raw = native_config("gepa")
    raw["measurement"]["search"]["configuration"]["num_samples"] = 2
    raw["measurement"]["promotion"]["configuration"]["num_samples"] = 3
    _, config = prepare_plan(compile_config(raw))
    assert config["search"]["configuration"]["num_samples"] == 2
    assert config["promotion"]["configuration"]["num_samples"] == 3
    raw["measurement"]["search_samples"] = 4
    with pytest.raises(ValueError, match="search_samples conflicts"):
        prepare_plan(compile_config(raw))


def test_dispatch_constructs_native_bridge_without_callbacks(tmp_path, monkeypatch):
    import alphahebe.integrations.diana.optimization.optimize as native

    observed = []
    monkeypatch.setattr(
        native, "run", lambda config, output, **kw: observed.append(config) or {"promoted": False}
    )
    report = run_plan(compile_config(native_config()), tmp_path)
    assert report["method"] == "textgrad"
    assert observed[0]["artifact"]["agent"]["config"]["system_prompt"] == "Solve carefully."


@pytest.mark.parametrize(
    "change",
    [
        {"measurement": {"repeats": 2}},
        {"budgets": {"improver_calls": 1}},
        {"artifact": {"constraints": {"x": 2}}},
        {"search": {"frontier": "ignore"}},
        {"internal_models": {"critic": {"model": "ignored"}}},
        {"optimizer": {"unknown": True}},
    ],
)
def test_unsupported_settings_fail_before_work(change, tmp_path):
    raw = native_config()
    for name, values in change.items():
        raw[name].update(values)
    with pytest.raises(ValueError):
        run_plan(compile_config(raw), tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_resume_rejected_before_artifacts(tmp_path):
    with pytest.raises(ValueError, match="resume"):
        run_plan(compile_config(native_config()), tmp_path / "new", resume=True)
    assert not (tmp_path / "new").exists()


def test_inner_resume_refusal_preserves_scorer_receipt(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.optimization import optimize
    from alphahebe.workflows.baselines.unified import write_plan

    plan = compile_config(native_config("gepa"))
    write_plan(plan, tmp_path)
    receipt = tmp_path / "scorer-preflight.json"
    receipt.write_bytes(b'{"original": true}\n')

    def refuse(*args, **kwargs):
        raise ValueError("Resume requires the original call journal")

    monkeypatch.setattr(optimize, "run", refuse)
    with pytest.raises(ValueError, match="original call journal"):
        run_plan(plan, tmp_path, resume=True, scorer_preflight=[{"backend": "podman"}])
    assert receipt.read_bytes() == b'{"original": true}\n'


def test_budget_translates_actual_units_and_rejects_duplicate_authorities():
    raw = native_config()
    assert asdict(_budget(compile_config(raw)))["task_calls"] == 3
    raw["optimizer"]["budget"] = {"task_calls": 9}
    with pytest.raises(ValueError, match="duplicates"):
        _budget(compile_config(raw))


def test_budget_reservations_unknown_recovery_and_failures(tmp_path):
    path = tmp_path / "ledger.json"
    limits = BudgetSpec(solver_calls=2)
    ledger = BudgetLedger(limits, path=path)
    first = ledger.reserve("solver_calls", call_id="first")
    ledger.settle(first, outcome="unknown")
    ledger.settle(first, outcome="unknown")
    ledger = BudgetLedger(limits, path=path)
    second = ledger.reserve("solver_calls", call_id="second")
    assert ledger._used("solver_calls") == 2
    ledger.settle(first, outcome="failed")
    ledger.settle(second, outcome="complete")
    assert ledger.state["reserved"]["solver_calls"] == 0
    with pytest.raises(ValueError, match="exhausted"):
        ledger.reserve("solver_calls")
    with pytest.raises(ValueError, match="limits changed"):
        BudgetLedger(BudgetSpec(solver_calls=3), path=path)


def test_duplicate_reservation_never_overwrites_unknown_effect():
    ledger = BudgetLedger(BudgetSpec(solver_calls=5))
    ledger.reserve("solver_calls", call_id="a")
    before = copy.deepcopy(ledger.state)
    with pytest.raises(UnifiedSpecificationError, match="duplicate"):
        ledger.reserve("solver_calls", call_id="a")
    assert ledger.state == before


@pytest.mark.parametrize(
    "options", [{"engine": {"bogus": True}}, {"steps": "bad"}, {"batch_size": 0}]
)
def test_invalid_method_contract_rejected_before_native_execution(options, tmp_path):
    config = native_config()
    config["optimizer"] = options
    config["search"].pop("iterations")
    with pytest.raises((TypeError, ValueError)):
        run_plan(compile_config(config), tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_resume_setting_requires_explicit_resume_action(tmp_path):
    config = native_config()
    config["resume"] = {"enabled": True}
    with pytest.raises(ValueError, match="requires --resume"):
        run_plan(compile_config(config), tmp_path / "run")
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("key", ["harness", "model", "benchmark", "proposer"])
def test_legacy_only_namespace_not_silently_ignored(key):
    config = native_config()
    config[key] = {"name": "ignored"}
    with pytest.raises(ValueError, match="Legacy-only"):
        compile_config(config)


def test_native_credential_environment_maps_remain_references():
    config = native_config()
    config["measurement"]["search"]["credential_env"] = {"api_key": "PUBLIC_MODEL_KEY"}
    _, prepared = prepare_plan(compile_config(config))
    assert prepared["search"]["credential_env"] == {"api_key": "PUBLIC_MODEL_KEY"}
    config["measurement"]["search"]["credential_env"]["api_key"] = "secret value"
    with pytest.raises(ValueError, match="environment references"):
        compile_config(config)


def test_duplicate_batch_controls_rejected():
    config = native_config()
    config["search"]["batch_size"] = 3
    config["optimizer"]["batch_size"] = 2
    with pytest.raises(ValueError, match="batch_size duplicates"):
        prepare_plan(compile_config(config))


def test_cli_added_declarations_cannot_evade_conflicts():
    config = native_config()
    config["search"].pop("iterations")
    config["optimizer"]["steps"] = 4
    plan = compile_config(config, overrides={"search.iterations": 9})
    with pytest.raises(ValueError, match="duplicates"):
        prepare_plan(plan)


def test_artifact_agent_cannot_override_declared_target():
    config = native_config()
    config["artifact"]["agent"] = {"name": "deepseek_harness", "version": "other", "config": {}}
    with pytest.raises(ValueError, match="artifact.agent"):
        prepare_plan(compile_config(config))


def test_explicit_completion_cap_reaches_solver_and_reflection():
    raw = native_config()
    raw["target"]["config"]["max_tokens"] = 10000
    raw["internal_models"]["reflection"]["max_tokens"] = 20000
    _, config = prepare_plan(compile_config(raw))
    assert config["artifact"]["agent"]["config"]["max_tokens"] == 789
    assert config["optimizer"]["reflection"]["max_tokens"] == 789


def test_target_credentials_reach_both_envelopes_and_conflicts_fail():
    raw = native_config()
    raw["target"]["model"]["api_key_env"] = "SOLVER_SECRET_ENV"
    _, config = prepare_plan(compile_config(raw))
    for authority in ("search", "promotion"):
        assert config[authority]["credential_env"] == {"api_key": "SOLVER_SECRET_ENV"}
    raw["measurement"]["search"]["credential_env"] = {"api_key": "OTHER_ENV"}
    with pytest.raises(ValueError, match="references conflict"):
        prepare_plan(compile_config(raw))


@pytest.mark.parametrize("receipt", [None, [{"backend": "podman", "task": "fixture"}]])
def test_legacy_delegation_preserves_output_and_resume(tmp_path, monkeypatch, receipt):
    from alphahebe.workflows.baselines import runner
    from alphahebe.workflows.baselines.config import read_yaml

    observed = []

    def run(spec, output, *, resume, scorer_preflight):
        observed.append((output, resume, scorer_preflight))
        output.mkdir(exist_ok=True)
        return {"result": {}, "spec_digest": "legacy"}

    monkeypatch.setattr(runner, "run_baseline", run)
    raw = read_yaml("tests/fixtures/legacy_examples/comparison_recipes/pi_qwen_gepa_ale.yaml")
    plan = compile_config(raw)
    assert (
        run_plan(plan, tmp_path, resume=True, scorer_preflight=receipt)["spec_digest"] == "legacy"
    )
    assert observed == [(tmp_path, True, receipt)]


@pytest.mark.parametrize("config_override", [{"model": "different"}, {"api_base": "http://other"}])
def test_direct_envelopes_use_canonical_frozen_target_guards(config_override):
    raw = native_config()
    raw["target"]["config"].update(config_override)
    with pytest.raises(ValueError, match="frozen inputs"):
        prepare_plan(compile_config(raw))


@pytest.mark.parametrize(
    ("benchmark", "search_tasks", "promotion_tasks"),
    [
        ("frontier_cs", {"problem_ids": [1]}, {"problem_ids": [2]}),
        (
            "sky_harbor",
            {"tasks": [{"id": "search", "task_tree_sha256": "1" * 64}]},
            {"tasks": [{"id": "promotion", "task_tree_sha256": "2" * 64}]},
        ),
    ],
)
@pytest.mark.parametrize("method", ["textgrad", "skillopt"])
def test_budgeted_prompt_adapters_use_the_explicit_task_inventory(
    benchmark, search_tasks, promotion_tasks, method
):
    from alphahebe.integrations.diana.optimization.optimize import validate_run_budget

    raw = native_config(method)
    if method == "skillopt":
        raw["artifact"] = {
            "kind": "skill",
            "skill": {"name": "solver-guidance", "instructions": "Solve carefully."},
        }
    for authority, tasks in (("search", search_tasks), ("promotion", promotion_tasks)):
        raw["measurement"][authority]["configuration"].update(
            benchmark_name=benchmark, scorer_name=benchmark, benchmark_config=tasks
        )
    raw["run_budget"] = {"search_measurements": 1, "promotion_measurements": 2}

    route, config = prepare_plan(compile_config(raw))

    assert route == "native"
    assert validate_run_budget(config)[1] == [1, 1]
    raw["run_budget"]["promotion_measurements"] = 1
    with pytest.raises(ValueError, match="promotion_measurements cannot cover required capacity"):
        prepare_plan(compile_config(raw))


def test_explicit_reflection_cap_is_not_replaced_by_an_undeclared_method_default():
    raw = native_config()
    raw["budgets"].pop("output_tokens")
    raw["internal_models"]["reflection"]["max_tokens"] = 16000
    _, config = prepare_plan(compile_config(raw))
    assert config["optimizer"]["reflection"]["max_tokens"] == 16000
    assert config["artifact"]["agent"]["config"]["max_tokens"] == 123
    assert config["optimizer"]["budget"]["max_tokens"] == 2048


def test_optimizer_reflection_binding_reaches_its_native_owner():
    raw = native_config()
    binding = raw["internal_models"].pop("reflection")
    raw["optimizer"]["reflection"] = binding
    _, config = prepare_plan(compile_config(raw))
    assert config["optimizer"]["reflection"]["model"] == binding["model"]
    raw["internal_models"]["reflection"] = binding
    with pytest.raises(ValueError, match="duplicates"):
        prepare_plan(compile_config(raw))


@pytest.mark.parametrize("value", [0, True, float("nan")])
def test_invalid_transport_option_fails_before_output(value, tmp_path):
    raw = native_config()
    raw["internal_models"]["reflection"]["request_timeout_s"] = value
    with pytest.raises((ValueError, TypeError)):
        run_plan(compile_config(raw), tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


def test_measurement_concurrency_and_timeout_reach_real_envelope_owner():
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    raw = native_config()
    raw["measurement"].update(concurrency=3, timeout_seconds=17)
    _, config = prepare_plan(compile_config(raw))
    for authority in ("search", "promotion"):
        envelope = EvaluationEnvelope(**config[authority])
        assert envelope.configuration["max_concurrent"] == 3
        assert envelope.timeout_seconds == 17
    raw["measurement"]["search"]["configuration"]["max_concurrent"] = 2
    with pytest.raises(ValueError, match="concurrency conflicts"):
        prepare_plan(compile_config(raw))


def test_benchmark_concurrency_retains_historical_default_identity():
    from alphahebe.workflows.baselines.config import load_spec
    from alphahebe.workflows.baselines.runner import _envelope_kwargs

    raw = {
        "harness": {"name": "pi", "config": {"runtime": "process", "pi_bin": "/tmp/pi"}},
        "model": {"name": "solver", "api_base": "http://127.0.0.1:18952/v1"},
        "algorithm": {"name": "none"},
        "benchmark": {"name": "ale_bench", "config": {"problem_ids": ["ahc027"]}},
    }
    spec = load_spec(raw)
    assert "max_concurrent" not in spec.resolved()["benchmark"]
    assert (
        "max_concurrent"
        not in _envelope_kwargs(spec, "promotion", credentials=True)["configuration"]
    )
    raw["benchmark"]["max_concurrent"] = 4
    spec = load_spec(raw)
    assert spec.resolved()["benchmark"]["max_concurrent"] == 4
    assert (
        _envelope_kwargs(spec, "promotion", credentials=True)["configuration"]["max_concurrent"]
        == 4
    )


def test_gepa_engine_rejects_invalid_options_before_target_dispatch(tmp_path):
    raw = native_config("gepa")
    raw["optimizer"]["engine"] = {"reflection_minibatch_size": 0}
    with pytest.raises(ValueError, match="reflection_minibatch_size"):
        run_plan(compile_config(raw), tmp_path / "must-not-exist")
    assert not (tmp_path / "must-not-exist").exists()


def test_gepa_supported_engine_settings_reach_native_validator():
    from alphahebe.optimization.methods.text.gepa.engine import validate_options

    raw = native_config("gepa")
    engine = {
        "reflection_strategy": "combee",
        "candidate_selection_strategy": "pareto",
        "objective": "Reduce errors",
        "background": "Preserve successful reasoning",
        "reflection_minibatch_size": 2,
        "cache_evaluation": True,
        "evaluation": {"parallel": False, "max_workers": 1},
        "combee": {"duplication_factor": 3, "batch_reflection": True},
    }
    raw["optimizer"]["engine"] = engine
    _, config = prepare_plan(compile_config(raw))
    prepared = validate_options(config["optimizer"]["engine"])
    assert prepared["options"] == engine
    assert prepared["duplication_factor"] == 3
    assert prepared["reflection_minibatch_size"] == 2


def test_relative_python_preserves_virtualenv_symlink(tmp_path):
    import sys

    from alphahebe.workflows.baselines.unified import _resolve_relative_paths

    (tmp_path / "venv-python").symlink_to(sys.executable)
    resolved = _resolve_relative_paths({"training": {"python": "venv-python"}}, tmp_path)
    assert resolved["training"]["python"] == str(tmp_path / "venv-python")


def test_proposer_rejects_unknown_settings_without_starting_runtime():
    from alphahebe.workflows.baselines.dispatch import _proposer

    with pytest.raises(ValueError, match="unexpected keyword"):
        _proposer(
            {
                "kind": "structured_chat",
                "model": "m",
                "base_url": "http://localhost/v1",
                "silent_override": True,
            },
            base_dir=".",
        )


def test_run_budget_is_independent_and_freezes_provider_retry_capacity():
    raw = native_config()
    raw["run_budget"] = {
        "search_measurements": 8,
        "promotion_measurements": 2,
        "reflection_calls": 2,
        "wall_seconds": 30,
    }
    plan = compile_config(raw)
    _, config = prepare_plan(plan)
    assert config["optimizer"]["budget"]["reflection_calls"] == 5
    assert config["run_budget"]["reflection_calls"] == 2
    assert config["search"]["configuration"]["task_retries"] == 0
    assert config["promotion"]["configuration"]["task_retries"] == 0
    raw["measurement"]["promotion"]["configuration"]["task_retries"] = 1
    with pytest.raises(ValueError, match="promotion_measurements.*capacity"):
        prepare_plan(compile_config(raw))
    raw["run_budget"]["promotion_measurements"] = 4
    _, changed = prepare_plan(compile_config(raw))
    assert changed["promotion"]["configuration"]["task_retries"] == 1
    assert compile_config(raw).identity != plan.identity


def test_numeric_campaign_reuses_actual_parser_and_dispatch_owner(tmp_path, monkeypatch):
    import alphahebe.workflows.numeric.campaign as owner

    model = {
        "provider": "local",
        "model": "test",
        "base_url": "http://127.0.0.1:18952/v1",
        "api_key_env": "LOCAL_TEST_KEY",
        "timeout_seconds": 15,
    }
    raw = {
        "method": "agent_driven",
        "mode": "agent",
        "campaign": {
            "repository": "history",
            "run_id": "existing",
            "parent_version_id": "v1",
            "optimizer": {**model, "isolate_process_group": False},
            "decision": model,
            "budget": {
                "improver_calls": 1,
                "wall_seconds": 30,
                "optimizer_calls": 1,
                "target_measurements": 8,
                "training_steps": 0,
            },
            "max_turns": 1,
        },
    }
    observed = []
    monkeypatch.setattr(
        owner,
        "run_campaign",
        lambda config, *, output: observed.append((config, output)) or {"completed": True},
    )
    plan = compile_config(raw, base_dir=tmp_path)
    route, config = prepare_plan(plan)
    assert route == "campaign"
    assert config["repository"] == str(tmp_path / "history")
    result = run_plan(plan, tmp_path / "result")
    assert observed[0][0]["budget"]["wall_seconds"] == 30
    assert observed[0][1] == tmp_path / "result" / "campaign"
    assert result["result"] == {"completed": True}
    raw["run_budget"] = {"wall_seconds": 1}
    with pytest.raises(ValueError, match="controls belong to pipeline"):
        prepare_plan(compile_config(raw, base_dir=tmp_path))


def test_option_ledger_covers_canonical_training_and_transport_fields():
    import inspect
    from dataclasses import fields

    from alphahebe.integrations.providers.openai import OpenAIMessageLLM
    from alphahebe.workflows.baselines.config import TrainingSpec
    from alphahebe.workflows.baselines.unified import option_ledger

    keys = {row["key"] for row in option_ledger()}
    assert {"training." + item.name for item in fields(TrainingSpec)} <= keys
    assert {
        "internal_models.reflection." + name
        for name in inspect.signature(OpenAIMessageLLM).parameters
        if name != "client"
    } <= keys


@pytest.mark.parametrize(
    "kind, change",
    [
        ("structured_chat", {"timeout_seconds": -1}),
        ("structured_chat", {"request_timeout_s": float("nan")}),
        ("structured_chat", {"enable_thinking": "yes"}),
        ("structured_chat", {"reasoning_effort": ""}),
        ("codex", {"auth_file": "auth.json"}),
        ("codex", {"timeout_seconds": False}),
        ("codex", {"attempt_timeout_seconds": float("inf")}),
        ("codex", {"max_attempts": 0}),
    ],
)
def test_proposer_transport_options_fail_before_runtime(tmp_path, monkeypatch, kind, change):
    from alphahebe.workflows.baselines.dispatch import _proposer

    def no_executable_lookup(*_):
        pytest.fail("Configuration validation must not inspect or start executables")

    monkeypatch.setattr("shutil.which", no_executable_lookup)
    settings = {
        "kind": kind,
        "model": "fixture",
        "base_url": "http://localhost:18952/v1",
        "api_key_env": "HEBE_TEST_KEY",
        **change,
    }
    with pytest.raises(ValueError):
        _proposer(settings, base_dir=tmp_path)


@pytest.mark.parametrize(
    "change, delivery_retries",
    [
        ({}, 3),
        ({"auto_compaction": False}, 1),
        ({"verify_context_tokens": False}, 1),
        ({"require_tool_call": True}, 1),
        ({"compaction_reserve_tokens": 1}, 1),
    ],
)
def test_pi_proposer_delivery_policy_fails_before_sdk(
    tmp_path, monkeypatch, change, delivery_retries
):
    from alphahebe.integrations.pi.session import PiOptimizerSession
    from alphahebe.workflows.baselines.dispatch import _proposer

    def no_preflight(*_):
        pytest.fail("Configuration validation must not start the SDK")

    monkeypatch.setattr(PiOptimizerSession, "preflight", no_preflight)
    runtime = {
        "provider": "openai",
        "model": "fixture",
        "api_key_env": "HEBE_TEST_KEY",
        "base_url": "http://localhost:18952/v1",
        "max_tokens": 128,
        "context_window": 4096,
        "max_model_calls": 3,
        "auto_compaction": True,
        "verify_context_tokens": True,
        "compaction_reserve_tokens": 256,
        "compaction_keep_recent_tokens": 256,
    }
    valid = _proposer({"kind": "pi", "runtime": runtime}, base_dir=tmp_path)
    assert valid["runtime"]["max_model_calls"] == 3
    with pytest.raises(ValueError):
        _proposer(
            {"kind": "pi", "runtime": {**runtime, **change}, "delivery_retries": delivery_retries},
            base_dir=tmp_path,
        )


@pytest.mark.parametrize("solution_start", ["original", "best"])
@pytest.mark.parametrize("method", ["gepa", "textgrad", "skillopt"])
def test_math_block_budget_counts_each_inner_solve(solution_start, method):
    from alphahebe.integrations.diana.optimization.optimize import validate_run_budget

    raw = native_config(method)
    if method == "skillopt":
        raw["artifact"] = {
            "kind": "skill",
            "skill": {"name": "guidance", "instructions": "Solve carefully."},
        }
    for authority, mode in (("search", "train"), ("promotion", "test")):
        raw["measurement"][authority]["configuration"].update(
            benchmark_name="evox_problems",
            scorer_name="evox_problems",
            task_retries=0,
            benchmark_config={
                "repository_path": "/fixture/skydiscover",
                "revision": "a" * 40,
                "problems": [{"id": "fixture", "path": "benchmarks/math/fixture", "mode": mode}],
            },
        )
    raw["measurement"].update(solution_rounds=3, solution_start=solution_start)
    raw["run_budget"] = {"search_measurements": 6, "promotion_measurements": 6}
    _, config = prepare_plan(compile_config(raw))
    assert config["solution_start"] == solution_start
    assert config["solution_rounds"] == 3
    assert validate_run_budget(config)[1] == [3, 3]
    raw["run_budget"]["promotion_measurements"] = 5
    with pytest.raises(ValueError, match="promotion_measurements cannot cover required capacity"):
        prepare_plan(compile_config(raw))

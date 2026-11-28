"""Real pinned GEPA/Diana, cached restart, independent gate and process replay."""

import copy
import json
import os
import subprocess
import sys

import pytest

from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.runs import RunRepository
from tests.integration.diana.runtime.test_execution import material
from tests.integration.diana.runtime.test_execution import model_endpoint as _model_endpoint

model_endpoint = _model_endpoint


class Reflection:
    run_identity = {"provider": "deterministic-reflection-fixture"}

    def __init__(self):
        self.calls = []

    def propose(self, messages):
        self.calls.append(messages)
        return "```Perform addition```"

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        assert timeout_s > 0
        return MessageLLMResult(
            self.propose(messages),
            f"fixture-{len(self.calls)}",
            {"physical_attempts": 1, "usage": {"output_tokens": 5}},
        )


def configuration(endpoint):
    def evaluation(task, problem):
        return {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {"problems": [{"id": task, "problem": problem, "answer": "5"}]},
            }
        }

    return {
        "method": "gepa",
        "artifact": {"kind": "configuration", "agent": material(endpoint)},
        "search": evaluation("train", "Add 1 and 4"),
        "promotion": evaluation("heldout", "Add 2 and 3"),
        "optimizer": {
            "steps": 1,
            "budget": {"task_calls": 6, "verify_calls": 6, "reflection_calls": 4},
        },
        "max_trials": 6,
    }


@pytest.mark.parametrize("strategy", ["standard", "combee"])
def test_gepa_real_backend_diana_gate_resume_and_replay(tmp_path, model_endpoint, strategy):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["optimizer"]["engine"] = {"reflection_strategy": strategy}
    if strategy == "combee":
        config["optimizer"]["engine"]["combee"] = {
            "duplication_factor": 1,
            "batch_reflection": False,
            "require_concurrent_transport": False,
        }
    model = Reflection()
    output = tmp_path / "run"
    result = run(config, output, reflection=model)
    assert result["promoted"]
    repository = RunRepository(output / "history")
    n_executions, n_requests, n_reflections = (
        len(repository.list_executions("gepa")),
        len(requests),
        len(model.calls),
    )
    assert n_requests >= 3 and n_reflections >= 1
    method_calls = json.loads((output / "private/method-calls.json").read_text())["state"]["calls"]
    observed = [c["result"] for c in method_calls if c["request"]["kind"] == "reflection"]
    assert observed and all(r["backend_metadata"]["physical_attempts"] == 1 for r in observed)
    assert all(r["backend_metadata"]["usage"]["output_tokens"] == 5 for r in observed)
    reflection_text = json.dumps(model.calls)
    assert "Add 2 and 3" not in reflection_text
    assert '"ground_truth"' not in reflection_text
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests and len(model.calls) == n_reflections
    assert len(repository.list_executions("gepa")) == n_executions
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphacore_cli.improvement.replay",
            str(repository.root),
            result["selected_execution"],
            str(output / "private/promotion.json"),
            "--output",
            str(tmp_path / "replay"),
            "--key",
            "selected-replay",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["status"] == "complete"
    journals = {p: p.read_bytes() for p in (output / "private").glob("*-calls.json")}
    assert len(requests) == n_requests + 1
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests + 1 and len(model.calls) == n_reflections
    assert len(repository.list_executions("gepa")) == n_executions + 1
    assert all(path.read_bytes() == saved for path, saved in journals.items())
    changed = copy.deepcopy(config)
    changed["max_trials"] += 1
    with pytest.raises(Exception, match="idempotency|identity|different|conflict"):
        run(changed, output, resume=True, reflection=model)


def test_split_overlap_rejected_before_output_creation(tmp_path):
    config = configuration("http://unused")
    config["promotion"] = copy.deepcopy(config["search"])
    with pytest.raises(ValueError, match="disjoint"):
        run(config, tmp_path / "absent", reflection=Reflection())
    assert not (tmp_path / "absent").exists()


def test_outer_budget_counts_real_samples_and_reflection_without_charging_replay(
    tmp_path, model_endpoint
):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["run_budget"] = {
        "search_measurements": 6,
        "promotion_measurements": 2,
        "reflection_calls": 4,
    }
    model = Reflection()
    output = tmp_path / "outer-budget"
    result = run(config, output, reflection=model)
    reserved = result["run_budget"]["reserved"]
    assert reserved["search_measurements"] + reserved["promotion_measurements"] == len(requests)
    assert reserved["promotion_measurements"] == 2
    assert reserved["reflection_calls"] == len(model.calls)
    before = len(requests), len(model.calls)
    assert run(config, output, reflection=model, resume=True) == result
    assert (len(requests), len(model.calls)) == before
    changed = copy.deepcopy(config)
    changed["run_budget"]["reflection_calls"] += 1
    with pytest.raises(ValueError, match="identity"):
        run(changed, output, reflection=model, resume=True)
    assert (len(requests), len(model.calls)) == before


def test_aggregate_gepa_reflection_retains_original_tasks_and_excludes_private_feedback(
    tmp_path, model_endpoint
):
    """Real GEPA reflection sees projected task details, not evaluator-private fields."""
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    training = [
        {"id": "train-zero", "problem": "Training context: first original task.", "answer": "0"},
        {
            "id": "train-other",
            "problem": "Training context: second original task.",
            "answer": "PRIVATE_GOLD_SENTINEL",
            "memory_mode": "PRIVATE_METADATA_SENTINEL",
        },
    ]
    config["search"]["configuration"]["benchmark_config"]["problems"] = training
    config["promotion"]["configuration"]["benchmark_config"]["problems"] = [
        {"id": "heldout", "problem": "PRIVATE_HELDOUT_PROBLEM", "answer": "PRIVATE_HELDOUT_GOLD"}
    ]
    model = Reflection()
    output = tmp_path / "aggregate"
    result = run(config, output, reflection=model)
    assert model.calls, "The test must capture an actual GEPA reflection request"
    reflected = "\n".join(message["content"] for call in model.calls for message in call)
    for task in training:
        assert task["problem"] in reflected
        assert task["id"] in reflected
    assert "per_task" in reflected and "trajectory" in reflected
    assert "predicted" in reflected and "score" in reflected
    for private in (
        "PRIVATE_GOLD_SENTINEL",
        "PRIVATE_METADATA_SENTINEL",
        "PRIVATE_HELDOUT_PROBLEM",
        "PRIVATE_HELDOUT_GOLD",
        "ground_truth",
    ):
        assert private not in reflected

    solver_problems = [request["messages"][-1]["content"] for request in requests]
    for task in training:
        assert task["problem"] in solver_problems
    synthetic = "Evaluate the bound training tasks using this system prompt."
    assert synthetic not in solver_problems
    terminal = json.loads((output / "private/method-calls.json").read_text())["state"]["terminal"]
    baseline = json.loads(terminal["samples"][0]["completion"])
    assert baseline["score"] == 0.5
    assert baseline["feedback"]["per_task"] == {"train-zero": 1.0, "train-other": 0.0}
    allowed = {"task_id", "sample_index", "problem", "predicted", "score", "trajectory"}
    assert all(set(trace) == allowed for trace in baseline["feedback"]["traces"])
    search_results = list((output / "private/search").glob("*/result.json"))
    assert len(search_results) == result["trial_count"] == len(terminal["samples"])
    for path in search_results:
        records = json.loads(path.read_text())["records"]
        assert {record["task_id"] for record in records} == {task["id"] for task in training}
        assert len(records) == 2
        private_record = next(record for record in records if record["task_id"] == "train-other")
        assert private_record["ground_truth"] == "PRIVATE_GOLD_SENTINEL"
        assert private_record["task_metadata"]["memory_mode"] == "PRIVATE_METADATA_SENTINEL"
        assert private_record["rationale"]
        assert private_record["rationale"] not in reflected
    checkpoint = json.loads((output / "private/search-result.json").read_text())
    assert checkpoint["search_record"]["evaluation_unit"] == "complete-training-envelope"


def test_unchanged_gepa_winner_gets_heldout_evidence_and_can_resume(tmp_path, model_endpoint):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["optimizer"]["steps"] = 0
    model = Reflection()
    output = tmp_path / "unchanged"
    result = run(config, output, reflection=model)
    assert not result["promoted"] and result["reason"] == "no_change"
    assert result["selected_execution"]
    repository = RunRepository(output / "history")
    decisions = repository.list_promotions("gepa")
    assert len(decisions) == 1
    decision = decisions[0]
    assert decision.outcome == "retained" and decision.reason == "no_change"
    assert decision.selected_version_id == result["baseline_version"]
    assert decision.incumbent_execution_id == decision.candidate_execution_id
    assert decision.incumbent_execution_id == result["selected_execution"]
    executions = repository.list_executions("gepa")
    heldout = next(e for e in executions if e.execution_id == result["selected_execution"])
    assert heldout.status == "complete" and heldout.envelope["authority"] == "promotion"
    n_requests = len(requests)
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests and not model.calls
    assert repository.list_promotions("gepa") == decisions
    assert repository.list_executions("gepa") == executions


def test_failed_execution_preserves_failure_evidence_and_is_not_repeated(tmp_path):
    pytest.importorskip("gepa")
    config = configuration("http://127.0.0.1:1/v1")
    config["optimizer"]["steps"] = 0
    config["search"]["timeout_seconds"] = 0.01
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="method_failed"):
        run(config, output, reflection=Reflection())
    path = output / "private/search-calls.json"
    original = path.read_bytes()
    calls = json.loads(original)["state"]["calls"]
    assert len(calls) == 1
    evidence = calls[0]["result"]
    assert evidence["status"] == "failed"
    # The worker or its supervisor may reach the same deadline first.
    # Both must remain failed executions, never successful zero scores.
    assert any(kind in evidence["error"] for kind in ("TimeoutExpired", "TimeoutError"))
    repository = RunRepository(output / "history")
    executions = repository.list_executions("gepa")
    assert len(executions) == 1 and executions[0].status == "failed"
    with pytest.raises(RuntimeError, match="method_failed"):
        run(config, output, resume=True, reflection=Reflection())
    assert path.read_bytes() == original
    assert len(repository.list_executions("gepa")) == 1


def test_unchanged_winner_cannot_export_after_failed_heldout(tmp_path, model_endpoint):
    pytest.importorskip("gepa")
    endpoint, _requests = model_endpoint
    config = configuration(endpoint)
    config["optimizer"]["steps"] = 0
    config["promotion"]["timeout_seconds"] = 0.01
    output = tmp_path / "failed-promotion"
    with pytest.raises(RuntimeError, match="Promotion execution failed"):
        run(config, output, reflection=Reflection())
    assert not (output / "summary.json").exists()
    assert not (output / "selected").exists()
    repository = RunRepository(output / "history")
    executions = repository.list_executions("gepa")
    assert [e.status for e in executions].count("failed") == 1
    assert [e.status for e in executions].count("complete") == 1
    assert not repository.list_promotions("gepa")


def test_completed_wall_budget_stop_resumes_without_restarting_search(
    tmp_path, model_endpoint, monkeypatch
):
    pytest.importorskip("gepa")
    import alphahebe.optimization.methods.text.gepa.engine as engine
    from alphahebe.optimization.lifecycle.budget import ComputeMeter

    endpoint, requests = model_endpoint
    clock = [0.0]
    monkeypatch.setattr(
        engine, "ComputeMeter", lambda budget: ComputeMeter(budget, now=lambda: clock[0])
    )

    class SlowReflection:
        run_identity = {"provider": "controlled-wall-budget-fixture"}
        calls = 0

        def propose(self, messages):
            self.calls += 1
            clock[0] += 11.0
            return "```Perform addition```"

    config = configuration(endpoint)
    config["optimizer"]["budget"]["wall_time_s"] = 10
    output = tmp_path / "wall-stop"
    reflection = SlowReflection()
    original = run(config, output, reflection=reflection)
    checkpoint = json.loads((output / "private/search-result.json").read_text())
    assert original["reason"] == "no_change"
    assert "wall-time" in checkpoint["search_record"]["stop_reason"]
    journals = {p: p.read_bytes() for p in (output / "private").glob("*-calls.json")}
    request_count = len(requests)
    repository = RunRepository(output / "history")
    executions = repository.list_executions("gepa")

    def forbidden(*args, **kwargs):
        pytest.fail("A completed method must not restart the GEPA engine")

    monkeypatch.setattr(
        "alphahebe.optimization.methods.text.gepa.workflow.optimize_text", forbidden
    )
    assert run(config, output, resume=True, reflection=reflection) == original
    assert len(requests) == request_count and reflection.calls == 1
    assert repository.list_executions("gepa") == executions
    assert all(p.read_bytes() == saved for p, saved in journals.items())
    assert json.loads((output / "private/search-result.json").read_text()) == checkpoint


def ale_configuration(
    search_mode, promotion_mode, *, search_problems=None, promotion_problems=None
):
    def evaluation(mode, problems):
        return {
            "configuration": {
                "benchmark_name": "ale_bench",
                "scorer_name": "ale_bench",
                "benchmark_config": {
                    "lite_version": True,
                    "problem_ids": problems or ["ahc027"],
                    "code_language": "cpp20",
                },
                "scorer_config": {"evaluation_mode": mode},
            },
            "imports": ("alphadiana.benchmarks.ale.ale_bench",),
        }

    return {
        "search": evaluation(search_mode, search_problems),
        "promotion": evaluation(promotion_mode, promotion_problems),
    }


def evox_configuration(search_mode, promotion_mode):
    def evaluation(mode):
        return {
            "configuration": {
                "benchmark_name": "evox_problems",
                "scorer_name": "evox_problems",
                "benchmark_config": {
                    "repository_path": "/opt/skydiscover",
                    "revision": "700711ec4c37d0be677456f66d38461310c0bcf8",
                    "problems": [
                        {
                            "id": "third_autocorr_ineq",
                            "path": "benchmarks/math/third_autocorr_ineq",
                            "mode": mode,
                        }
                    ],
                },
            },
            "imports": ("alphadiana.benchmarks.skydiscover.problems",),
        }

    return {"search": evaluation(search_mode), "promotion": evaluation(promotion_mode)}


def test_ale_bench_split_accepts_public_search_and_private_promotion():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    search, promotion = _envelopes(ale_configuration("public", "private"))
    assert search.configuration["scorer_config"]["evaluation_mode"] == "public"
    assert promotion.configuration["scorer_config"]["evaluation_mode"] == "private"


@pytest.mark.parametrize("artifact_kind", ["configuration", "source"])
def test_pi_ale_optimization_envelopes_bind_workspace_without_changing_split(artifact_kind):
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    recipe = ale_configuration("public", "private")
    recipe["artifact"] = {
        "kind": artifact_kind,
        "agent": {"name": "pi", "config": {"workspace_output_file": "solution.cpp"}},
    }
    bound = _envelopes(recipe)
    for key, mode, envelope in zip(
        ("search", "promotion"), ("public", "private"), bound, strict=True
    ):
        settings = recipe[key]["configuration"]["scorer_config"]
        assert "submission_source" not in settings
        assert envelope.configuration["scorer_config"] == {
            **settings,
            "evaluation_mode": mode,
            "submission_source": "workspace",
        }
        settings["submission_source"] = "workspace"
    assert [envelope.public_identity() for envelope in bound] == [
        envelope.public_identity() for envelope in _envelopes(recipe)
    ]


def test_ale_bench_split_rejects_matching_modes_and_problem_drift():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    with pytest.raises(ValueError, match="public-seed search"):
        _envelopes(ale_configuration("public", "public"))
    with pytest.raises(ValueError, match="same problem set"):
        _envelopes(
            ale_configuration(
                "public", "private", promotion_problems=["ahc026"], search_problems=["ahc027"]
            )
        )


def test_evox_split_requires_train_test_modes_on_one_pinned_checkout():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    search, promotion = _envelopes(evox_configuration("train", "test"))
    assert search.configuration["benchmark_config"]["problems"][0]["mode"] == "train"
    with pytest.raises(ValueError, match="train-mode search"):
        _envelopes(evox_configuration("test", "test"))
    drifted = evox_configuration("train", "test")
    drifted["promotion"]["configuration"]["benchmark_config"]["revision"] = "0" * 40
    with pytest.raises(ValueError, match="pinned checkout"):
        _envelopes(drifted)


def test_hle_verified_cannot_drive_optimization():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = ale_configuration("public", "private")
    for authority in ("search", "promotion"):
        config[authority]["configuration"]["benchmark_name"] = "hle_verified"
        config[authority]["configuration"]["scorer_name"] = "hle_verified"
    with pytest.raises(ValueError, match="final-audit"):
        _envelopes(config)


def test_search_and_promotion_must_share_one_benchmark_family():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = ale_configuration("public", "private")
    config["promotion"]["configuration"]["benchmark_name"] = "evox_problems"
    with pytest.raises(ValueError, match="same benchmark family"):
        _envelopes(config)


def test_optimizer_option_fields_match_experiments_specification_validation():
    from alphahebe.integrations.diana.optimization.optimize import OPTIMIZER_OPTION_FIELDS
    from alphahebe.workflows.baselines.config import _OPTIMIZER_KEYS

    assert _OPTIMIZER_KEYS == {key: set(OPTIMIZER_OPTION_FIELDS[key]) for key in _OPTIMIZER_KEYS}


def test_split_validators_reject_missing_configuration_sections_with_value_errors():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = ale_configuration("public", "private")
    for authority in ("search", "promotion"):
        config[authority]["configuration"].pop("benchmark_config", None)
    with pytest.raises(ValueError, match="benchmark_config"):
        _envelopes(config)
    config = ale_configuration("public", "private")
    for authority in ("search", "promotion"):
        config[authority]["configuration"]["benchmark_name"] = "evox_problems"
        config[authority]["configuration"]["scorer_name"] = "evox_problems"
        config[authority]["configuration"]["benchmark_config"] = {
            "repository_path": "/opt/skydiscover",
            "revision": "0" * 40,
        }
    with pytest.raises(ValueError, match="problems list"):
        _envelopes(config)


def test_evox_split_rejects_config_drift_and_duplicate_ids():
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = evox_configuration("train", "test")
    config["search"]["configuration"]["benchmark_config"]["max_source_chars"] = 100
    with pytest.raises(ValueError, match="same problem definitions"):
        _envelopes(config)
    config = evox_configuration("train", "test")
    for authority in ("search", "promotion"):
        config[authority]["configuration"]["benchmark_config"]["problems"].append(
            {
                "id": "third_autocorr_ineq",
                "path": "benchmarks/math/third_autocorr_ineq",
                "mode": "train" if authority == "search" else "test",
            }
        )
    with pytest.raises(ValueError, match="repeats within one envelope"):
        _envelopes(config)


@pytest.mark.parametrize("scorer_config", [None, "public", ["public"], 5])
def test_ale_split_rejects_non_mapping_scorer_config_with_value_error(scorer_config):
    from alphahebe.integrations.diana.optimization.optimize import _envelopes

    config = ale_configuration("public", "private")
    config["search"]["configuration"]["scorer_config"] = scorer_config
    with pytest.raises(ValueError, match="mapping scorer_config"):
        _envelopes(config)


@pytest.mark.parametrize("run_id", ["pi-qwen-gepa-ale", "aflow", "meta_harness"])
def test_labeled_run_dispatches_on_method_and_labels_the_repository(
    tmp_path, model_endpoint, run_id
):
    pytest.importorskip("gepa")
    endpoint, _requests = model_endpoint
    config = configuration(endpoint)
    config["run_id"] = run_id
    output = tmp_path / "labeled-run"
    result = run(config, output, reflection=Reflection())
    assert result["run_id"] == run_id
    snapshot = json.loads((output / "private/search-result.json").read_text())
    assert snapshot["method"] == "gepa" and snapshot["run_id"] == run_id
    repository = RunRepository(output / "history")
    assert repository.list_executions(run_id)
    assert not repository.list_executions("gepa")
    assert run(config, output, resume=True, reflection=Reflection()) == result


def test_rejected_resume_writes_no_ghost_run(tmp_path):
    output = tmp_path / "run"
    (output / "private").mkdir(parents=True)
    (output / "private" / "history-access").write_text("test-token")
    repository = RunRepository(output / "history", protected_access_token="test-token")
    repository.create_run("gepa", {"seed": True})
    (output / "private" / "baseline.json").write_text('{"version": "seed"}')
    for journal in ("search", "promotion", "method"):
        (output / "private" / f"{journal}-calls.json").write_text("{}")
    config = configuration("http://unused")
    config["run_id"] = "flipped-identity-label"
    with pytest.raises(ValueError, match="not found"):
        run(config, output, resume=True, reflection=Reflection())
    reopened = RunRepository(output / "history", protected_access_token="test-token")
    assert reopened.get_run("gepa").run_id == "gepa"
    with pytest.raises(Exception, match="unknown run"):
        reopened.get_run("flipped-identity-label")


def test_resume_without_history_rejects_before_any_file_creation(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    with pytest.raises(FileNotFoundError, match="existing run history"):
        run(configuration("http://unused"), bare, resume=True, reflection=Reflection())
    assert list(bare.iterdir()) == []
    tokened = tmp_path / "tokened"
    (tokened / "private").mkdir(parents=True)
    (tokened / "private" / "history-access").write_text("test-token")
    with pytest.raises(FileNotFoundError, match="existing run history"):
        run(configuration("http://unused"), tokened, resume=True, reflection=Reflection())
    assert [path.name for path in tokened.iterdir()] == ["private"]
    tokenless = tmp_path / "tokenless"
    (tokenless / "history").mkdir(parents=True)
    (tokenless / "history" / "run.sqlite3").write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match="access token"):
        run(configuration("http://unused"), tokenless, resume=True, reflection=Reflection())
    assert [path.name for path in tokenless.iterdir()] == ["history"]
    baselineless = tmp_path / "baselineless"
    (baselineless / "history").mkdir(parents=True)
    (baselineless / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (baselineless / "private").mkdir()
    (baselineless / "private" / "history-access").write_text("test-token")
    with pytest.raises(FileNotFoundError, match="baseline record"):
        run(configuration("http://unused"), baselineless, resume=True, reflection=Reflection())
    assert sorted(path.name for path in baselineless.iterdir()) == ["history", "private"]
    journalless = tmp_path / "journalless"
    (journalless / "history").mkdir(parents=True)
    (journalless / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (journalless / "private").mkdir()
    (journalless / "private" / "history-access").write_text("test-token")
    (journalless / "private" / "baseline.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="call journals"):
        run(configuration("http://unused"), journalless, resume=True, reflection=Reflection())
    assert sorted(path.name for path in journalless.iterdir()) == ["history", "private"]
    aliased = tmp_path / "aliased"
    aliased.mkdir()
    (aliased / "history").symlink_to(journalless / "history")
    with pytest.raises(FileNotFoundError, match="original output tree"):
        run(configuration("http://unused"), aliased, resume=True, reflection=Reflection())
    assert [path.name for path in aliased.iterdir()] == ["history"]
    subcontainer = tmp_path / "subcontainer"
    (subcontainer / "history").mkdir(parents=True)
    (subcontainer / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (subcontainer / "private").mkdir()
    (subcontainer / "private" / "history-access").write_text("test-token")
    (subcontainer / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (subcontainer / "private" / f"{journal}-calls.json").write_text("{}")
    victim = tmp_path / "victim-evidence"
    victim.mkdir()
    (subcontainer / "private" / "promotion").symlink_to(victim)
    with pytest.raises(FileNotFoundError, match="original output tree"):
        run(configuration("http://unused"), subcontainer, resume=True, reflection=Reflection())
    assert list(victim.iterdir()) == []
    deviant = tmp_path / "deviant"
    (deviant / "history").mkdir(parents=True)
    (deviant / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (deviant / "private").mkdir()
    (deviant / "private" / "history-access").write_text("test-token")
    (deviant / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (deviant / "private" / f"{journal}-calls.json").write_text("{}")
    (deviant / "summary.json").mkdir()
    with pytest.raises(FileNotFoundError, match="original output tree"):
        run(configuration("http://unused"), deviant, resume=True, reflection=Reflection())
    unsearchable = tmp_path / "unsearchable"
    (unsearchable / "history").mkdir(parents=True)
    (unsearchable / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (unsearchable / "private").mkdir()
    (unsearchable / "private" / "history-access").write_text("test-token")
    (unsearchable / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (unsearchable / "private" / f"{journal}-calls.json").write_text("{}")
    os.chmod(unsearchable / "history", 0o600)
    try:
        with pytest.raises(FileNotFoundError, match="original output tree"):
            run(
                configuration("http://unused"),
                unsearchable,
                resume=True,
                reflection=Reflection(),
            )
    finally:
        os.chmod(unsearchable / "history", 0o755)
    shared = tmp_path / "shared-inode"
    (shared / "history").mkdir(parents=True)
    (shared / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (shared / "private").mkdir()
    (shared / "private" / "history-access").write_text("test-token")
    (shared / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (shared / "private" / f"{journal}-calls.json").write_text("{}")
    twin = tmp_path / "hardlink-twin"
    (twin / "history").mkdir(parents=True)
    os.link(shared / "history" / "run.sqlite3", twin / "history" / "run.sqlite3")
    (twin / "private").mkdir()
    (twin / "private" / "history-access").write_text("test-token")
    (twin / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (twin / "private" / f"{journal}-calls.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="original output tree"):
        run(configuration("http://unused"), twin, resume=True, reflection=Reflection())
    unlistable = tmp_path / "unlistable"
    (unlistable / "history").mkdir(parents=True)
    (unlistable / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (unlistable / "private").mkdir()
    (unlistable / "private" / "history-access").write_text("test-token")
    (unlistable / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (unlistable / "private" / f"{journal}-calls.json").write_text("{}")
    hidden_victim = tmp_path / "hidden-victim"
    hidden_victim.mkdir()
    (unlistable / "history" / "blobs").symlink_to(hidden_victim)
    os.chmod(unlistable / "history", 0o300)
    try:
        with pytest.raises(FileNotFoundError, match="original output tree"):
            run(
                configuration("http://unused"),
                unlistable,
                resume=True,
                reflection=Reflection(),
            )
        assert list(hidden_victim.iterdir()) == []
    finally:
        os.chmod(unlistable / "history", 0o755)
    locked = tmp_path / "fifo-locked"
    (locked / "history").mkdir(parents=True)
    (locked / "history" / "run.sqlite3").write_bytes(b"placeholder")
    (locked / "private").mkdir()
    (locked / "private" / "history-access").write_text("test-token")
    (locked / "private" / "baseline.json").write_text("{}")
    for journal in ("search", "promotion", "method"):
        (locked / "private" / f"{journal}-calls.json").write_text("{}")
    os.mkfifo(locked / ".lock")
    with pytest.raises(RuntimeError, match="not a regular file"):
        run(configuration("http://unused"), locked, resume=True, reflection=Reflection())


def test_failed_reflection_stops_before_any_more_solver_executions(tmp_path, model_endpoint):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint

    class BrokenReflection(Reflection):
        def propose(self, messages):
            self.requests_at_failure = len(requests)
            raise ConnectionError("reflection rejected")

    model = BrokenReflection()
    output = tmp_path / "failed-reflection"
    config = configuration(endpoint)
    config["optimizer"]["steps"] = 2
    with pytest.raises(RuntimeError, match="method_failed"):
        run(config, output, reflection=model)
    assert model.requests_at_failure > 0
    assert len(requests) == model.requests_at_failure
    assert not list((output / "private/promotion").glob("*/result.json"))
    calls = json.loads((output / "private/method-calls.json").read_text())["state"]["calls"]
    assert len(calls) == 1 and calls[0]["status"] == "pending"

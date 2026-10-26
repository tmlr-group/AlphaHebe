"""Real pinned GEPA/Diana, cached restart, independent gate and process replay."""

import copy
import json
import subprocess
import sys

import pytest

from alphahebe.integrations.diana.optimize import run
from alphahebe.runs import RunRepository
from alphahebe.search.sampling import MessageLLMResult
from tests.integrations.diana.test_execution import material
from tests.integrations.diana.test_execution import model_endpoint as _model_endpoint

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
            "alphahebe.integrations.diana.replay",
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
    n_requests = len(requests)
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests and not model.calls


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


def test_completed_wall_budget_stop_resumes_without_restarting_search(
    tmp_path, model_endpoint, monkeypatch
):
    pytest.importorskip("gepa")
    import alphahebe.methods.gepa.engine as engine
    from alphahebe.search.compute import ComputeMeter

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

    monkeypatch.setattr("alphahebe.methods.gepa.workflow.optimize_text", forbidden)
    assert run(config, output, resume=True, reflection=reflection) == original
    assert len(requests) == request_count and reflection.calls == 1
    assert repository.list_executions("gepa") == executions
    assert all(p.read_bytes() == saved for p, saved in journals.items())
    assert json.loads((output / "private/search-result.json").read_text()) == checkpoint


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

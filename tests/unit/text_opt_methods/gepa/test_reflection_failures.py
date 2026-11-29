"""Provider failures must escape GEPA without another solver evaluation."""

import json
import sys

import pytest

from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeBudgetExceeded
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample
from alphahebe.optimization.methods.text.gepa import engine


class Solver:
    def __init__(self):
        self.calls = 0

    def propose(self, messages):
        self.calls += 1
        return "answer"


class BrokenReflection:
    def __init__(self, solver, error):
        self.solver = solver
        self.error = error
        self.at_failure = []

    def propose(self, messages):
        self.at_failure.append(self.solver.calls)
        raise self.error

    def propose_batch(self, messages):
        self.at_failure.append(self.solver.calls)
        raise self.error


def optimize(tmp_path, solver, reflection):
    return engine.optimize_text(
        seed_text="seed",
        trainset=[{"problem": "train"}],
        valset=[{"problem": "validation"}],
        task_llm=solver,
        reflection_llm=reflection,
        score_fn=lambda example, completion: (0.5, "ordinary feedback"),
        budget=ComputeBudget(task_calls=10, reflection_calls=4, verify_calls=10, wall_time_s=30),
        steps=2,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "run")},
        run_identity={"test": "reflection-failure"},
    )


def test_real_gepa_stops_on_reflection_failure(tmp_path):
    pytest.importorskip("gepa.optimize_anything")
    solver = Solver()
    error = ConnectionError("controlled provider failure")
    reflection = BrokenReflection(solver, error)
    with pytest.raises(ConnectionError) as caught:
        optimize(tmp_path, solver, reflection)
    assert caught.value is error
    assert len(reflection.at_failure) == 1
    assert solver.calls == reflection.at_failure[0]


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("budget_failure", [False, True])
def test_reflection_errors_and_budget_exit_remain_distinct(
    tmp_path, monkeypatch, batch, budget_failure
):
    pytest.importorskip("gepa.optimize_anything")
    solver = Solver()
    error = (
        ComputeBudgetExceeded("reflection exhausted")
        if budget_failure
        else ConnectionError("offline")
    )
    reflection = BrokenReflection(solver, error)
    continued = []

    def swallowing_optimizer(**kwargs):
        model = kwargs["config"].reflection.reflection_lm
        try:
            if batch:
                model.batch_complete([[{"role": "user", "content": "revise"}]])
            else:
                model("revise")
        except Exception:
            continued.append(True)
        raise AssertionError("GEPA continued after a failed reflection")

    monkeypatch.setattr(
        sys.modules["gepa.optimize_anything"], "optimize_anything", swallowing_optimizer
    )
    if budget_failure:
        best, details = optimize(tmp_path, solver, reflection)
        assert best == "seed"
        assert details["stop_reason"].startswith("budget_exceeded:")
    else:
        with pytest.raises(ConnectionError) as caught:
            optimize(tmp_path, solver, reflection)
        assert caught.value is error
    assert not continued
    assert len(reflection.at_failure) == 1


class ObservedJSONReflection:
    def __init__(self, results):
        self.results = iter(results)
        self.calls = []

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        self.calls.append((messages, timeout_s))
        value = next(self.results)
        if isinstance(value, Exception):
            raise value
        return value


class PromptSolver:
    def __init__(self):
        self.prompts = []

    def sample(self, system_prompt, problem):
        self.prompts.append(system_prompt)
        return TaskSample(completion=system_prompt)


def optimize_json(tmp_path, solver, reflection):
    return engine.optimize_text(
        seed_text="seed",
        trainset=[{"problem": "train"}],
        valset=[{"problem": "validation"}],
        task_llm=solver,
        reflection_llm=reflection,
        score_fn=lambda example, completion: (0.3 if completion == "seed" else 0.7, "feedback"),
        budget=ComputeBudget(task_calls=10, reflection_calls=2, verify_calls=10, wall_time_s=None),
        steps=2,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "run"), "reflection_strategy": "json_prompt"},
        run_identity={"test": "native-json-reflection"},
    )


def test_real_gepa_skips_exhausted_json_round_then_continues(tmp_path):
    pytest.importorskip("gepa.optimize_anything")
    solver = PromptSolver()
    reflection = ObservedJSONReflection(
        [
            MessageLLMResult("", "exhausted", {"outcome": "no_proposal", "physical_attempts": 2}),
            MessageLLMResult(
                json.dumps({"prompt": "candidate"}), "complete", {"physical_attempts": 1}
            ),
        ]
    )
    best, details = optimize_json(tmp_path, solver, reflection)
    assert best == "candidate"
    assert len(reflection.calls) == 2
    assert all(timeout is None for _, timeout in reflection.calls)
    assert details["calls"] == {"task": 5, "reflection": 2, "verify": 5}
    assert details["call_accounting"]["outcomes"]["reflection"]["known_physical_attempts"] == 3
    assert details["json_prompt"]["observations"][0]["observations"][0]["outcome"] == "no_proposal"
    assert "" not in solver.prompts


def test_real_gepa_transport_failure_does_not_reenter_reflection_or_solve(tmp_path):
    pytest.importorskip("gepa.optimize_anything")
    solver = PromptSolver()
    reflection = ObservedJSONReflection([ConnectionError("controlled provider failure")])
    with pytest.raises(ConnectionError):
        optimize_json(tmp_path, solver, reflection)
    assert len(reflection.calls) == 1
    assert solver.prompts == ["seed", "seed"]


def test_real_gepa_rejects_bad_json_then_evaluates_only_valid_next_candidate(tmp_path):
    pytest.importorskip("gepa.optimize_anything")
    solver = PromptSolver()
    reflection = ObservedJSONReflection(
        [
            MessageLLMResult('{"prompt":"a","prompt":"b"}', "invalid", {"physical_attempts": 1}),
            MessageLLMResult('{"prompt":"candidate"}', "valid", {"physical_attempts": 1}),
        ]
    )
    best, details = optimize_json(tmp_path, solver, reflection)
    assert best == "candidate"
    assert len(reflection.calls) == 2
    assert set(solver.prompts) == {"seed", "candidate"}
    assert details["json_prompt"]["observations"][0]["observations"][0]["outcome"] == "no_proposal"

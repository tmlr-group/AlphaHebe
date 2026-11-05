"""Provider failures must escape GEPA without another solver evaluation."""

import sys

import pytest

from alphahebe.search.compute import ComputeBudget, ComputeBudgetExceeded
from alphahebe.text_opt_methods.gepa import engine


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

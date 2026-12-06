"""Prompt methods receive real target output with controller-owned scoring."""

import json
from importlib import import_module
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.optimization.prompt_workflow import DianaPromptOptimizer
from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeBudgetExceeded
from alphahebe.optimization.lifecycle.contracts.trials import TrialBudget
from tests.integration.diana.runtime.test_execution import model_endpoint as model_endpoint


class Trials:
    trials_used = 0

    def __init__(self):
        self.prompts = []

    def run(self, candidate, *, candidate_id, **kwargs):
        self.trials_used += 1
        self.prompts.append(candidate)
        return SimpleNamespace(candidate_id=candidate_id, score=1.0)


class Feedback:
    def _result(self, evidence):
        return {"records": [{"problem": "public problem", "predicted": "actual native answer"}]}

    def __call__(self, evidence):
        return {"traces": [{"predicted": "actual native answer"}]}


def optimizer(method="textgrad", **kwargs):
    return DianaPromptOptimizer(
        method=method,
        read_prompt=lambda x: x,
        replace_prompt=lambda _, text: text,
        candidate_digest=lambda _: "digest",
        reflection=SimpleNamespace(propose=lambda _: "rewrite"),
        feedback=kwargs.pop("feedback", Feedback()),
        **kwargs,
    )


def test_native_answer_and_score_are_bound_to_graph(monkeypatch):
    pytest.importorskip("textgrad")
    import alphahebe.optimization.methods.text.textgrad.optimizer as textgrad

    observed = {}

    def optimize_text(**kw):
        observed.update(kw)
        example = kw["trainset"][0]
        sample = kw["task_llm"].sample("changed prompt", example["problem"])
        assert sample.completion == "actual native answer"
        assert kw["score_fn"](example, sample.completion)[0] == 1
        with pytest.raises(ValueError, match="exact latest"):
            kw["score_fn"](example, "invented")
        return "changed prompt", {}

    monkeypatch.setattr(textgrad, "optimize_text", optimize_text)
    trials = Trials()
    result = optimizer(compute_budget=ComputeBudget(task_calls=3, verify_calls=4)).optimize(
        "baseline",
        budget=TrialBudget(8),
        run_trial=trials,
    )
    assert trials.prompts == ["baseline", "changed prompt"]
    assert result.candidate_config == "changed prompt"
    assert observed["budget"].task_calls == 2
    assert observed["budget"].verify_calls == 3
    assert observed["trainset"] == [{"problem": "public problem"}]


def test_invalid_execution_cannot_become_measured_zero():
    pytest.importorskip("textgrad", reason="requires the textgrad test profile")

    class Failed(Trials):
        def run(self, *args, **kwargs):
            raise RuntimeError("execution unavailable")

    with pytest.raises(RuntimeError, match="execution unavailable"):
        optimizer().optimize("baseline", budget=TrialBudget(2), run_trial=Failed())


def test_exhausted_budget_cannot_dispatch_baseline():
    trials = Trials()
    with pytest.raises(ComputeBudgetExceeded):
        optimizer(compute_budget=ComputeBudget(task_calls=0)).optimize(
            "baseline",
            budget=TrialBudget(2),
            run_trial=trials,
        )
    assert trials.trials_used == 0


@pytest.mark.parametrize(
    ("method", "benchmark", "scorer", "bounded"),
    [
        ("skillopt", "evox_problems", "evox_problems", True),
        ("textgrad", "evox_problems", "evox_problems", False),
        ("skillopt", "ale_bench", "ale_bench", False),
        ("skillopt", "evox_problems", "other", False),
    ],
)
def test_skillopt_bounded_reward_is_scoped_to_evox(monkeypatch, method, benchmark, scorer, bounded):
    pytest.importorskip(method)
    backend = import_module(f"alphahebe.optimization.methods.text.{method}.optimizer")
    measured = [(-1e9, False), (-0.25, True), (0.0, True), (0.93, True), (1.18, True), (2.65, True)]
    measurements = iter([measured[2], *measured])
    rewards = []

    class ScientificTrials(Trials):
        def run(self, candidate, *, candidate_id, **kwargs):
            evidence = super().run(candidate, candidate_id=candidate_id, **kwargs)
            evidence.score, evidence.correct = next(measurements)
            return evidence

    class ScientificFeedback(Feedback):
        def _result(self, evidence):
            row = super()._result(evidence)["records"][0]
            row.update(benchmark_name=benchmark, scorer_name=scorer, correct=evidence.correct)
            return {"records": [row]}

        def __call__(self, evidence):
            return {"raw_score": evidence.score}

    def optimize_text(**kwargs):
        example = kwargs["trainset"][0]
        for index, (raw_score, _) in enumerate(measured):
            sample = kwargs["task_llm"].sample(f"scientific prompt {index}", example["problem"])
            reward, feedback = kwargs["score_fn"](example, sample.completion)
            assert json.loads(feedback)["raw_score"] == raw_score
            rewards.append(reward)
        return "changed prompt", {}

    monkeypatch.setattr(backend, "optimize_text", optimize_text)
    optimizer(method=method, feedback=ScientificFeedback()).optimize(
        "baseline", budget=TrialBudget(7), run_trial=ScientificTrials()
    )
    if bounded:
        assert rewards[0] == 0
        assert 0 < rewards[1] < rewards[2] < rewards[3] < rewards[4] < rewards[5] < 1
    else:
        assert rewards == [score for score, _ in measured]


def test_real_textgrad_graph_uses_diana_completion_and_private_gate(tmp_path, model_endpoint):
    pytest.importorskip("textgrad")
    from alphahebe.integrations.diana.optimization.optimize import run
    from tests.integration.diana.optimization.test_optimization import configuration

    class Reflection:
        run_identity = {"provider": "constructed-textgrad-fixture"}

        def __init__(self):
            self.calls = []

        def propose(self, messages):
            self.calls.append(messages)
            return "<IMPROVED_VARIABLE>Perform addition</IMPROVED_VARIABLE>"

    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["method"] = "textgrad"
    config["max_trials"] = 6
    config["optimizer"] = {
        "steps": 1,
        "budget": {"task_calls": 6, "verify_calls": 6, "reflection_calls": 4},
    }
    reflection = Reflection()
    result = run(config, tmp_path / "run", reflection=reflection)
    assert result["promoted"]
    assert len(requests) >= 5
    seen = json.dumps(reflection.calls)
    assert "Add 1 and 4" in seen
    assert "Add 2 and 3" not in seen

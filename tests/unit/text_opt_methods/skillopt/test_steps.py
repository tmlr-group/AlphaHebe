"""Actual pinned components and their reference recipe, without network calls."""

import json

import pytest

from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeBudgetExceeded
from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text
from alphahebe.optimization.methods.text.skillopt.steps import SkillOptSteps


class Task:
    def __init__(self):
        self.calls = []

    def propose(self, messages):
        self.calls.append(messages)
        return (
            "yes"
            if "improved" in messages[0]["content"] or messages[-1]["content"] == "train-success"
            else "no"
        )


class Reflection:
    def __init__(self):
        self.calls = []

    def propose(self, messages):
        self.calls.append(messages)
        candidate = {
            "reasoning": "Use measured feedback",
            "skill_candidates": [
                {
                    "new_skill": "improved",
                    "title": "improve",
                    "change_summary": ["answer correctly"],
                }
            ],
        }
        # The official analyst wraps the proposed rewrite; its merger returns
        # the payload directly. This fixture supplies text, not the algorithm.
        return json.dumps(
            candidate if "Patches to merge" in messages[-1]["content"] else {"patch": candidate}
        )


def options(tmp_path, task, reflection, mode, **overrides):
    return dict(
        seed_text="seed",
        trainset=[{"problem": "train", "gold": "PRIVATE-GOLD"}],
        valset=[{"problem": "selection", "gold": "PRIVATE-GOLD"}],
        task_llm=task,
        reflection_llm=reflection,
        score_fn=lambda inst, text: (float(text == "yes"), "use correctness feedback"),
        budget=ComputeBudget(task_calls=20, reflection_calls=10, verify_calls=20),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / mode), "execution_mode": mode},
        run_identity={"test": "official-components"},
        **overrides,
    )


@pytest.mark.parametrize("contrast", [False, True])
def test_component_recipe_matches_reference_sampling_gate_and_candidate(tmp_path, contrast):
    pytest.importorskip("skillopt")
    runs = []
    for mode in ("reference", "steps"):
        task, reflection = Task(), Reflection()
        config = options(tmp_path, task, reflection, mode)
        if contrast:
            config["batch_size"] = 2
            config["trainset"].append({"problem": "train-success", "gold": "PRIVATE-GOLD"})
        best, extras = optimize_text(**config)
        runs.append((best, extras, task, reflection))
    original, components = runs
    assert original[0] == components[0] == "improved\n"
    assert (
        original[1]["skillopt_summary"]["best_selection_hard"]
        == components[1]["skillopt_summary"]["best_selection_hard"]
        == 1
    )
    assert original[2].calls == components[2].calls
    assert len(original[3].calls) == len(components[3].calls) >= 1
    assert "PRIVATE-GOLD" not in json.dumps(components[3].calls)
    assert (
        components[1]["skillopt_summary"]["skill_calls"][0]["id"]
        == "diagnosis/success-failure-contrast"
    )
    assert "mutation/workflow-edit" not in components[3].calls[0][0]["content"]
    if contrast:
        assert [call["id"] for call in components[1]["skillopt_summary"]["skill_calls"]] == [
            "diagnosis/success-failure-contrast",
            "diagnosis/success-failure-contrast",
            "mutation/full-rewrite",
        ]
    manifest = json.loads((tmp_path / "steps/alphahebe_run_manifest.json").read_text())
    assert "skillopt-component-steps-v1" in json.dumps(manifest)


def test_component_budget_failure_is_not_swallowed_and_bridge_is_restored(tmp_path):
    pytest.importorskip("skillopt")
    from skillopt.gradient import reflect

    original = reflect.chat_optimizer
    config = options(tmp_path, Task(), Reflection(), "steps")
    config["budget"] = ComputeBudget(task_calls=20, reflection_calls=0, verify_calls=20)
    with pytest.raises(ComputeBudgetExceeded):
        optimize_text(**config)
    assert reflect.chat_optimizer is original
    assert not (tmp_path / "steps/summary.json").exists()


def test_component_resume_rejected_before_creating_output(tmp_path):
    config = options(tmp_path, Task(), Reflection(), "steps")
    config["optimizer_config"]["resume"] = True
    with pytest.raises(ValueError, match="do not support resume"):
        optimize_text(**config)
    assert not (tmp_path / "steps").exists()


def test_component_receipts_reject_tampering_and_double_consumption(tmp_path):
    pytest.importorskip("skillopt")
    evidence = tmp_path / "rollout/predictions/item/conversation.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("[]")

    class Adapter:
        def reflect(self, *args, **kwargs):
            return [
                {
                    "source_type": "failure",
                    "patch": {"skill_candidates": [{"new_skill": "improved"}]},
                }
            ]

    steps = SkillOptSteps(Adapter())
    analysis = steps.analyze([{"id": "item", "hard": 0}], "seed", tmp_path, seed=0)
    analysis.failure[0]["skill_candidates"][0]["new_skill"] = "tampered"
    with pytest.raises(ValueError, match="unconsumed analysis"):
        steps.merge(analysis, batch_size=1)
    other = SkillOptSteps(Adapter())
    analysis = other.analyze([{"id": "item", "hard": 0}], "seed", tmp_path, seed=0)
    from alphahebe.optimization.lifecycle._internal.prompt_metering import MeteredLLM
    from alphahebe.optimization.lifecycle.budget import ComputeMeter
    from alphahebe.optimization.methods.text.skillopt.optimizer import _bridge_optimizer_model

    with _bridge_optimizer_model(
        MeteredLLM(Reflection(), ComputeMeter(ComputeBudget()), "reflection")
    ):
        merged = other.merge(analysis, batch_size=1)
    candidate = other.rewrite(merged)
    gate = other.admit(
        candidate,
        candidate_score=1,
        current_score=0,
        best_text="seed",
        best_score=0,
        best_step=0,
        step=1,
    )
    assert gate.best_skill == "improved\n"
    with pytest.raises(ValueError, match="measured candidate"):
        other.admit(
            candidate,
            candidate_score=1,
            current_score=0,
            best_text="seed",
            best_score=0,
            best_step=0,
            step=1,
        )

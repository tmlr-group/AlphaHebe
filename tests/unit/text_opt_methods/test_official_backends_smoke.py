"""CPU smoke tests against the installed official GEPA and SkillOpt packages."""

from __future__ import annotations

import json

import pytest

from alphahebe.optimization.lifecycle.budget import ComputeBudget

RUN_IDENTITY = {"test_endpoint": "official-backend-smoke"}


class CandidateAwareTaskLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        return "good completion" if "improved" in system else "bad completion"


class MixedCandidateAwareTaskLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        question = messages[-1]["content"]
        if "improved" in system or question == "already-good":
            return "good completion"
        return "bad completion"


class GEPAReflectionLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return "```\nimproved prompt\n```"


class SkillOptReflectionLLM:
    def propose(self, messages: list[dict[str, str]]) -> str:  # noqa: ARG002
        return json.dumps(
            {
                "patch": {
                    "reasoning": "Fix the observed failure.",
                    "skill_candidates": [
                        {
                            "title": "Improved",
                            "change_summary": ["Fix failure"],
                            "new_skill": "improved prompt",
                        }
                    ],
                }
            }
        )


class MixedSkillOptReflectionLLM:
    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    def propose(self, messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        self.system_prompts.append(system)
        if system.startswith("You will be given complete skill candidates"):
            return json.dumps(
                {
                    "reasoning": "Combine failure and success evidence.",
                    "skill_candidates": [
                        {
                            "title": "Improved",
                            "change_summary": ["Retain success and fix failure"],
                            "new_skill": "improved prompt",
                            "support_count": 2,
                            "source_type": "mixed",
                        }
                    ],
                }
            )
        source = "failure" if "failed agent trajectories" in system else "success"
        return json.dumps(
            {
                "batch_size": 1,
                "failure_summary": [],
                "success_patterns": [],
                "patch": {
                    "reasoning": f"Learn from {source}.",
                    "skill_candidates": [
                        {
                            "title": source.title(),
                            "change_summary": [f"Use {source} evidence"],
                            "new_skill": f"{source} candidate",
                        }
                    ],
                },
            }
        )


def _score(inst, completion) -> tuple[float, str]:  # noqa: ARG001
    return float(completion.startswith("good")), "gold-free feedback"


def _budget() -> ComputeBudget:
    return ComputeBudget(
        task_calls=10,
        reflection_calls=4,
        verify_calls=10,
        wall_time_s=60,
    )


def test_official_gepa_one_step_improves_candidate() -> None:
    pytest.importorskip("gepa.optimize_anything")
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=GEPAReflectionLLM(),
        score_fn=_score,
        budget=_budget(),
        steps=1,
        batch_size=1,
    )

    assert best == "improved prompt"
    assert extras["best_val"] == 1.0
    assert extras["candidate_count"] == 2


def test_official_gepa_reflection_budget_stops_run() -> None:
    pytest.importorskip("gepa.optimize_anything")
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=GEPAReflectionLLM(),
        score_fn=_score,
        budget=ComputeBudget(
            task_calls=10,
            reflection_calls=0,
            verify_calls=10,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=1,
    )

    assert best == "seed prompt"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["reflection"] == 0


def test_official_gepa_resumes_bound_state(tmp_path) -> None:
    pytest.importorskip("gepa.optimize_anything")
    from alphahebe.optimization.methods.text.gepa.engine import optimize_text

    run_dir = tmp_path / "gepa-resume"
    common = {
        "seed_text": "seed prompt",
        "trainset": [{"problem": "train", "gold": "hidden"}],
        "valset": [{"problem": "val", "gold": "hidden"}],
        "task_llm": CandidateAwareTaskLLM(),
        "reflection_llm": GEPAReflectionLLM(),
        "score_fn": _score,
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    first, _ = optimize_text(
        budget=_budget(),
        steps=1,
        optimizer_config={"run_dir": str(run_dir)},
        **common,
    )
    # Budgets are part of the frozen manifest, not an implicit resume override.
    with pytest.raises(ValueError, match="current run identity"):
        optimize_text(
            budget=ComputeBudget(
                task_calls=10, reflection_calls=0, verify_calls=10, wall_time_s=60
            ),
            steps=2,
            optimizer_config={"run_dir": str(run_dir), "resume": True},
            **common,
        )
    resumed, extras = optimize_text(
        budget=_budget(),
        steps=2,
        optimizer_config={"run_dir": str(run_dir), "resume": True},
        **common,
    )

    assert first == "improved prompt"
    assert resumed == "improved prompt"
    assert extras["best_val"] == 1.0
    assert extras["calls"]["reflection"] <= _budget().reflection_calls


def test_official_skillopt_one_step_reaches_accept_new_best(tmp_path) -> None:
    pytest.importorskip("skillopt.datasets.base")
    from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=SkillOptReflectionLLM(),
        score_fn=_score,
        budget=_budget(),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "improved prompt\n"
    assert extras["best_val"] == 1.0
    assert extras["skillopt_summary"]["total_steps"] == 1
    assert extras["skillopt_summary"]["total_accepts"] == 1


def test_official_skillopt_resumes_from_runtime_state(tmp_path) -> None:
    pytest.importorskip("skillopt.datasets.base")
    from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text

    run_dir = tmp_path / "skillopt-resume"
    common = {
        "seed_text": "seed prompt",
        "trainset": [{"problem": "train", "gold": "hidden"}],
        "valset": [{"problem": "val", "gold": "hidden"}],
        "task_llm": CandidateAwareTaskLLM(),
        "reflection_llm": SkillOptReflectionLLM(),
        "score_fn": _score,
        "budget": _budget(),
        "batch_size": 1,
        "run_identity": RUN_IDENTITY,
    }
    optimize_text(
        steps=1,
        optimizer_config={"run_dir": str(run_dir)},
        **common,
    )
    best, _ = optimize_text(
        steps=2,
        optimizer_config={"run_dir": str(run_dir), "resume": True},
        **common,
    )
    state = json.loads((run_dir / "runtime_state.json").read_text(encoding="utf-8"))

    assert best == "improved prompt\n"
    assert state["last_completed_step"] == 2


def test_official_skillopt_reflects_on_success_and_failure(tmp_path) -> None:
    pytest.importorskip("skillopt.datasets.base")
    from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text

    reflection = MixedSkillOptReflectionLLM()
    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[
            {"problem": "needs-improvement", "gold": "hidden"},
            {"problem": "already-good", "gold": "hidden"},
        ],
        valset=[{"problem": "val", "gold": "hidden"}],
        task_llm=MixedCandidateAwareTaskLLM(),
        reflection_llm=reflection,
        score_fn=_score,
        budget=ComputeBudget(
            task_calls=10,
            reflection_calls=3,
            verify_calls=10,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=2,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-mixed-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "improved prompt\n"
    assert extras["best_val"] == 1.0
    assert extras["calls"]["reflection"] == 3
    assert any("failed agent trajectories" in prompt for prompt in reflection.system_prompts)
    assert any("successful agent trajectories" in prompt for prompt in reflection.system_prompts)
    assert any(
        prompt.startswith("You will be given complete skill candidates")
        for prompt in reflection.system_prompts
    )


def test_official_skillopt_reflection_budget_stops_run(tmp_path) -> None:
    pytest.importorskip("skillopt.datasets.base")
    from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text

    best, extras = optimize_text(
        seed_text="seed prompt",
        trainset=[{"problem": "train", "gold": "hidden"}],
        valset=[],
        task_llm=CandidateAwareTaskLLM(),
        reflection_llm=SkillOptReflectionLLM(),
        score_fn=_score,
        budget=ComputeBudget(
            task_calls=2,
            reflection_calls=0,
            verify_calls=2,
            wall_time_s=60,
        ),
        steps=1,
        batch_size=1,
        optimizer_config={"run_dir": str(tmp_path / "skillopt-budget-run")},
        run_identity=RUN_IDENTITY,
    )

    assert best == "seed prompt"
    assert extras["stop_reason"].startswith("budget_exceeded")
    assert extras["calls"]["reflection"] == 0


def test_official_optimize_anything_frontend_delegates_bounded_trials(tmp_path, monkeypatch):
    pytest.importorskip("gepa.optimize_anything")
    from gepa.utils.stop_condition import MaxCandidateProposalsStopper

    from alphahebe.workflows.optimize_anything import OptimizeAnythingRequest, optimize_anything

    monkeypatch.chdir(tmp_path)
    evaluated = []

    def evaluate(candidate):
        evaluated.append(candidate)
        return float("improved" in candidate), {"feedback": "public measured feedback"}

    result = optimize_anything(
        OptimizeAnythingRequest(
            "seed",
            "Improve measured score",
            "gepa",
            4,
            engine_config={
                "reflection": {"reflection_lm": lambda _: "```improved prompt```"},
                "stop_callbacks": [MaxCandidateProposalsStopper(1)],
            },
            run_dir=str(tmp_path / "engine"),
        ),
        evaluate_trial=evaluate,
    )
    assert result.engine == "gepa" and result.frontend == "optimize_anything"
    assert result.candidate == "improved prompt" and result.score == 1
    assert 1 <= len(evaluated) <= 4
    assert (tmp_path / "engine/evaluations").is_dir()
    assert not (tmp_path / "outputs").exists()

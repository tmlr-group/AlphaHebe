"""Native prompt algorithms over real, search-only Diana target completions.

The first bridge supports one frozen problem and one sample per search execution.
The controller retains artifact mutation and independent promotion authority.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeBudgetExceeded
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample
from alphahebe.optimization.methods.text.gepa.workflow import _workflow_reflection


def validate_options(method, options):
    """Preflight this bridge's supported subset before any target observation."""
    for key, minimum in (("steps", 0), ("batch_size", 1)):
        value = options.get(key, 1)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    engine = options.get("engine", {})
    if not isinstance(engine, dict):
        raise ValueError("engine must be a mapping")
    allowed = {"role_description", "strategy_skill"} if method == "textgrad" else {"execution_mode"}
    if set(engine) - allowed:
        raise ValueError(
            f"Unsupported {method} bridge engine settings: {sorted(set(engine) - allowed)}"
        )
    if "role_description" in engine and (
        not isinstance(engine["role_description"], str) or not engine["role_description"].strip()
    ):
        raise ValueError("role_description must be nonempty text")
    if engine.get("strategy_skill") not in {None, "dependency-feedback"}:
        raise ValueError("Unknown TextGrad strategy skill")
    if method == "skillopt" and engine.get("execution_mode", "reference") not in (
        "reference",
        "steps",
    ):
        raise ValueError("SkillOpt execution_mode must be reference or steps")
    ComputeBudget.from_config(options.get("budget"))


class DianaPromptOptimizer:
    def __init__(
        self,
        *,
        method,
        read_prompt,
        replace_prompt,
        candidate_digest,
        reflection,
        feedback,
        steps=1,
        batch_size=1,
        compute_budget=None,
        options=None,
        journal=None,
        run_identity=None,
    ):
        validate_options(
            method, {"steps": steps, "batch_size": batch_size, "engine": options or {}}
        )
        self.method_id = method
        self.read_prompt = read_prompt
        self.replace_prompt = replace_prompt
        self.digest = candidate_digest
        self.reflection = reflection
        self.feedback = feedback
        self.steps, self.batch_size = steps, batch_size
        self.compute = compute_budget or ComputeBudget()
        self.options = dict(options or {})
        self.journal, self.run_identity = journal, run_identity
        if set(self.options) & {"resume", "run_dir"}:
            raise ValueError(
                "Diana prompt methods do not support resume or external run directories"
            )

    def optimize(self, incumbent, *, budget, run_trial):
        # Only public search evidence reaches this adapter. It never receives the
        # independent promotion collector, scores or protected task definition.
        labels, failures, observations = [], [], []
        owner = self

        def execute(prompt, timeout_s=None):
            candidate = owner.replace_prompt(incumbent, prompt)
            evidence = run_trial.run(
                candidate,
                candidate_id=f"prompt-{len(labels):06d}",
                **({"timeout_s": timeout_s} if timeout_s is not None else {}),
            )
            labels.append(evidence.candidate_id)
            result = owner.feedback._result(evidence)
            records = result["records"]
            if len(records) != 1 or not isinstance(records[0].get("predicted"), str):
                raise ValueError("Prompt bridge requires one real target completion per execution")
            row = records[0]
            if not isinstance(row.get("problem"), str) or not row["predicted"].strip():
                raise ValueError("Prompt bridge requires a problem and nonempty target answer")
            projected = owner.feedback(evidence)
            score = evidence.score
            if (
                owner.method_id == "skillopt"
                and row.get("benchmark_name") == row.get("scorer_name") == "evox_problems"
            ):
                correct = row.get("correct")
                if not isinstance(correct, bool):
                    raise ValueError("EvoX SkillOpt requires a completed candidate verdict")
                # Keep invalid submissions at zero. The monotonic projection
                # reserves the middle of SkillOpt's range for valid scores;
                # the evaluator score remains in the evidence and feedback.
                score = 0.5 + math.atan(score) / (2 * math.pi) if correct else 0.0
            observation = (row["problem"], row["predicted"], score, projected)
            observations.append(observation)
            return observation

        if self.compute.task_calls < 1 or self.compute.verify_calls < 1:
            raise ComputeBudgetExceeded(
                "A baseline observation requires task and verifier capacity"
            )
        started = time.monotonic()
        if self.method_id == "textgrad":
            from alphahebe.optimization.methods.text.textgrad.optimizer import optimize_text
        else:
            import importlib.util

            if importlib.util.find_spec("skillopt") is None:
                raise RuntimeError(
                    "The pinned SkillOpt optional dependency is required before execution"
                )
            from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text
        initial = execute(self.read_prompt(incumbent), self.compute.wall_time_s)
        remaining_time = self.compute.wall_time_s - (time.monotonic() - started)
        if remaining_time <= 0:
            raise ComputeBudgetExceeded("Baseline exhausted the prompt-method deadline")
        example = {"problem": initial[0]}

        class Sampler:
            def sample(self, system_prompt, problem):
                return self.sample_with_timeout(system_prompt, problem, timeout_s=None)

            def sample_with_timeout(self, system_prompt, problem, *, timeout_s):
                try:
                    if problem != example["problem"]:
                        raise ValueError("Optimizer attempted to change the frozen target problem")
                    observed = execute(system_prompt, timeout_s)
                    if observed[0] != problem:
                        raise ValueError("Diana changed the frozen target problem")
                    # TextGrad's forward graph contains the native target answer,
                    # rather than a fabricated QA response or a score summary.
                    return TaskSample(completion=observed[1])
                except Exception as exc:
                    failures.append(exc)
                    raise

        def score(inst, completion):
            import json

            observed = observations[-1]
            if inst["problem"] != observed[0] or completion != observed[1]:
                raise ValueError("Scoring must consume the exact latest native target completion")
            return observed[2], json.dumps(observed[3], ensure_ascii=False)

        remaining = budget.max_trials - run_trial.trials_used
        compute = replace(
            self.compute,
            task_calls=min(self.compute.task_calls - 1, remaining),
            verify_calls=min(self.compute.verify_calls - 1, remaining),
            wall_time_s=remaining_time,
        )
        best, extras = optimize_text(
            seed_text=self.read_prompt(incumbent),
            trainset=[example],
            valset=[example],
            task_llm=Sampler(),
            reflection_llm=_workflow_reflection(
                self.reflection,
                self.journal,
                failures,
                self.compute.wall_time_s,
            ),
            score_fn=score,
            budget=compute,
            steps=self.steps,
            batch_size=self.batch_size,
            optimizer_config=self.options,
            run_identity=self.run_identity,
        )
        extras["bridge_baseline_calls"] = 1
        if failures:
            raise RuntimeError(
                "Native target execution failed; refusing partial optimizer output"
            ) from failures[0]
        return WorkflowCandidateProposal(
            self.method_id,
            self.digest(incumbent),
            self.replace_prompt(incumbent, best),
            mutation_record={"kind": "prompt_slot"},
            search_record={
                **extras,
                "trial_ids": labels,
                "evaluation_unit": "single-problem-native-target",
            },
        )

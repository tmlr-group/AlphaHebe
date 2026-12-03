"""Run Full SkillOpt over Diana's frozen engineering envelopes."""

from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.prompt import TaskSample

_STEP_ROLLOUT = re.compile(r"(?:^|/)(steps/step_[0-9]+)/rollout(?:/|$)")
_SLOW_ROLLOUT = re.compile(r"(?:^|/)(slow_update/epoch_[0-9]+)/rollout_prev(?:/|$)")
_META_ROLLOUT = re.compile(r"(?:^|/)(meta_skill/epoch_[0-9]+)/rollout_prev(?:/|$)")
_SLOW_CURRENT = re.compile(r"(?:^|/)(slow_update/epoch_[0-9]+)/rollout_curr(?:/|$)")
_META_CURRENT = re.compile(r"(?:^|/)(meta_skill/epoch_[0-9]+)/rollout_curr(?:/|$)")
_SELECTION_ROLLOUT = re.compile(
    r"(?:^|/)(?:selection_eval(?:_baseline)?|final_selection_eval|final_test)(?:/|$)"
)


class EngineeringSkillOptSampler:
    """Expose each frozen Diana task as one SkillOpt rollout."""

    def __init__(self, evaluate, agent, schedule, ledger):
        self.evaluate = evaluate
        self.agent = deepcopy(agent)
        self.schedule = schedule
        self.ledger = ledger
        self.sequence = 0
        self.split_by_task = {
            task_id: split
            for split in ("train", "validation", "test")
            for task_id in schedule[split]["configuration"]["benchmark_config"]["task_ids"]
        }

    def sample(self, system_prompt, problem):
        return self.sample_with_timeout(system_prompt, problem, timeout_s=None)

    def sample_with_timeout(self, system_prompt, problem, *, timeout_s):
        del timeout_s
        if problem not in self.split_by_task:
            raise ValueError(f"SkillOpt requested an unknown engineering task: {problem}")
        split = self.split_by_task[problem]
        self.sequence += 1
        label = f"skillopt-{split}-{self.sequence:06d}-{'train' if split == 'train' else 'val'}"
        candidate = deepcopy(self.agent)
        candidate["config"]["system_prompt"] = system_prompt
        entry = {
            "label": label,
            "split": split,
            "tasks": [problem],
            "artifact_digest": digest(candidate),
            "status": "dispatched",
            "cost": None,
            "score": None,
        }
        self.ledger.append(entry)
        result = self.evaluate(candidate, self.schedule[split], [problem], label)
        entry.update({key: result[key] for key in ("cost", "score", "status")})
        if result["status"] != "complete":
            raise RuntimeError(f"Incomplete SkillOpt {split} measurement {label}")
        score = result["score"]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or not 0 <= score <= 1
        ):
            raise ValueError("Full SkillOpt requires engineering scores in [0, 1]")
        completion = json.dumps(
            {
                "task_id": problem,
                "score": float(score),
                "status": result["status"],
                "feedback": result["feedback"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return TaskSample(completion=completion, trajectory_location=label)

    def score(self, instance, completion):
        payload = json.loads(completion)
        if payload.get("task_id") != instance["problem"]:
            raise ValueError("SkillOpt scoring must consume the latest exact task result")
        feedback = json.dumps(payload.get("feedback", {}), ensure_ascii=False, sort_keys=True)
        return float(payload["score"]), feedback


class SkillOptProposalScopes:
    """Group all reflection calls for one admitted engineering candidate."""

    def __init__(self, reflection):
        self.reflection = reflection
        self.active_key = None
        self.pending_key = None
        self.context = None

    def before_rollout(self, out_dir):
        path = Path(out_dir).as_posix()
        if _SELECTION_ROLLOUT.search(path):
            self.finish()
            return
        if _STEP_ROLLOUT.search(path) or _SLOW_ROLLOUT.search(path) or _META_ROLLOUT.search(path):
            self.finish()

    def after_rollout(self, out_dir):
        path = Path(out_dir).as_posix()
        for pattern in (_SLOW_ROLLOUT, _META_ROLLOUT, _STEP_ROLLOUT):
            match = pattern.search(path)
            if match:
                self.pending_key = match.group(1)
                return
        for pattern in (_SLOW_CURRENT, _META_CURRENT):
            match = pattern.search(path)
            if match:
                self.pending_key = match.group(1)
                self.begin_pending()
                return

    def begin_pending(self):
        if self.pending_key is not None:
            key, self.pending_key = self.pending_key, None
            self.begin(key)

    def begin(self, key):
        if key == self.active_key and self.context is not None:
            return
        self.finish()
        scope = getattr(self.reflection, "proposal_scope", None)
        if scope is None:
            self.active_key = key
            return
        self.context = scope()
        self.context.__enter__()
        self.active_key = key

    def finish(self):
        if self.context is not None:
            self.context.__exit__(None, None, None)
        self.context = None
        self.active_key = None
        self.pending_key = None


def run_skillopt_engineering(config, root, *, evaluate, optimizer=None, reflection=None):
    """Run the pinned official SkillOpt reference loop against Diana tasks."""

    if config["skillopt_engine"] is None:
        raise ValueError("SkillOpt engineering requires an explicit engine schedule")
    schedule = config["schedule"]
    train_ids = schedule["train"]["configuration"]["benchmark_config"]["task_ids"]
    validation_ids = schedule["validation"]["configuration"]["benchmark_config"]["task_ids"]
    test_ids = schedule["test"]["configuration"]["benchmark_config"]["task_ids"]
    if len(train_ids) % schedule["batch_size"]:
        raise ValueError("SkillOpt engineering Train must divide into equal batches")
    steps = len(train_ids) // schedule["batch_size"]
    if steps * schedule["epochs"] != config["candidate_slots"]:
        raise ValueError("SkillOpt step schedule does not match candidate slots")

    if reflection is None:
        from alphahebe.integrations.providers.codex_reflection import CodexReflectionLLM

        settings = dict(config["proposer"])
        kind = settings.pop("kind", None)
        if kind not in {"codex", "codex_remote"}:
            raise ValueError("Full SkillOpt engineering requires Codex reflection")
        reflection = CodexReflectionLLM(
            workspace=Path(root) / "reflection",
            kind=kind,
            **settings,
        )
    if optimizer is None:
        from alphahebe.optimization.methods.text.skillopt.optimizer import optimize_text

        optimizer = optimize_text

    ledger = []
    sampler = EngineeringSkillOptSampler(evaluate, config["agent"], schedule, ledger)
    scopes = SkillOptProposalScopes(reflection)
    engine = dict(config["skillopt_engine"])
    engine.update(run_dir=str(Path(root) / "skillopt"), resume=False)
    run_identity = {
        "schema": "alphahebe-engineering-skillopt-v1",
        "benchmark": schedule["train"]["configuration"]["benchmark_name"],
        "batch_size": schedule["batch_size"],
        "epochs": schedule["epochs"],
        "seed": schedule["seed"],
        "engine": engine,
        "reflection": getattr(reflection, "run_identity", digest(type(reflection).__name__)),
    }
    try:
        best_text, extras = optimizer(
            seed_text=config["agent"]["config"]["system_prompt"],
            trainset=[{"problem": task_id} for task_id in train_ids],
            valset=[{"problem": task_id} for task_id in validation_ids],
            task_llm=sampler,
            reflection_llm=reflection,
            score_fn=sampler.score,
            budget=ComputeBudget(
                task_calls=1_000_000,
                reflection_calls=None,
                verify_calls=1_000_000,
                max_tokens=32768,
                wall_time_s=None,
                seed=schedule["seed"],
            ),
            steps=steps,
            batch_size=schedule["batch_size"],
            optimizer_config=engine,
            run_identity=run_identity,
            proposal_scope_lifecycle=scopes,
        )
    finally:
        scopes.finish()
        write_json(Path(root) / "rollouts.json", ledger)

    selected = deepcopy(config["agent"])
    selected["config"]["system_prompt"] = best_text
    write_json(
        Path(root) / "frozen.json",
        {"selected": "skillopt", "agent": selected, "digest": digest(selected)},
    )
    final = evaluate(selected, schedule["test"], test_ids, "frozen-test")
    if final["status"] != "complete":
        raise RuntimeError("Incomplete frozen engineering Test")
    ledger.append(
        {
            "label": "frozen-test",
            "split": "test",
            "tasks": list(test_ids),
            "artifact_digest": digest(selected),
            "status": final["status"],
            "cost": final["cost"],
            "score": final["score"],
        }
    )
    write_json(Path(root) / "rollouts.json", ledger)
    summary = extras.get("skillopt_summary", {})
    total_steps = summary.get("total_steps", 0)
    total_skips = summary.get("total_skips", 0)
    new_candidates = (
        total_steps - total_skips if type(total_steps) is int and type(total_skips) is int else 0
    )
    result = {
        "selected": f"skillopt-step-{summary.get('best_step', 0)}",
        "artifact_digest": digest(selected),
        "test": final,
        "new_candidates": max(0, new_candidates),
        "rollouts": ledger,
        "skillopt": extras,
    }
    write_json(Path(root) / "skillopt.json", extras)
    return result

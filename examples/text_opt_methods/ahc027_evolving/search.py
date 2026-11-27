"""Bound GEPA and official AFlow to public, stateful solver evaluations."""

from __future__ import annotations

import ast
import copy
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from solver import MODEL, save, sha

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.diana.runtime.artifacts import (
    ConfigurationArtifactAdapter,
    DianaAgentConfigCodec,
    validate_configuration_candidate,
)
from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.budget import ComputeBudget
from alphahebe.optimization.lifecycle.contracts.trials import TrialBudget
from alphahebe.optimization.methods.text.aflow.optimizer import AFlowWorkflowOptimizer
from alphahebe.optimization.methods.text.gepa.workflow import GEPAWorkflowOptimizer
from alphahebe.runs import RunRepository
from alphahebe.runs.search_journal import SearchJournal

POLICY = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "system_prompt"))}))
CODEC = DianaAgentConfigCodec()
OBJECTIVE = (
    "Improve the natural-language instructions for a separate Python coding agent on ahc027. "
    "Optimize how it advances an inherited solution using tools, previous programs and public "
    "feedback. Aim for lower total dirt and preserve acceptance on all cases. Prioritize "
    "general, transferable guidance for testing and improving solutions. Only total dirt is "
    "optimized. A single case may have higher dirt if the aggregate is lower and all cases "
    "remain accepted. Have the agent try a concrete change even when the inherited source "
    "passes. Use accepted tests as a guard before delivering the final file. "
    "Edit only instructions."
)
REFLECTION_LIMIT = 1024
SOURCE_SYNTAX = re.compile(r"(?m)^\s*(?:import\s|from\s+\S+\s+import\s|def\s|class\s)")


def prompt_of(candidate):
    return candidate["config"]["system_prompt"]


def digest(candidate):
    return sha(CODEC.dump(candidate).content.decode())


def replace_prompt(parent, prompt):
    if not isinstance(prompt, str) or not 32 <= len(prompt.strip()) <= 3200:
        raise CandidateValidationError("Propose one 32 to 3200 character harness instruction")
    if "```" in prompt or "data:" in prompt or SOURCE_SYNTAX.search(prompt):
        raise CandidateValidationError("Harness instructions may not carry an executable solver")
    try:
        parsed = ast.parse(prompt)
    except SyntaxError:
        pass
    else:
        if parsed.body:
            raise CandidateValidationError("Harness instructions must be prose, not Python")
    updated = copy.deepcopy(parent)
    updated["config"]["system_prompt"] = prompt.strip()
    validate_configuration_candidate(parent, updated, POLICY)
    return updated


class PromptSlot(ConfigurationArtifactAdapter):
    def __init__(self, directory, incumbent):
        super().__init__(
            RunRepository(directory / "repository"),
            "public-ahc027",
            policy=POLICY,
            method_id="aflow",
        )
        self.seen = {digest(incumbent)}

    def proposal_instructions(self):
        return (
            "Write the complete replacement English instruction as plain text inside <graph>. "
            "Include a short non-empty <modification> and an empty <prompt></prompt>."
        )

    def parse_artifact(self, parent, serialized):
        text = serialized.strip()
        if text.startswith(("{", "[")):
            prompt = self._prompt_from_json(parent, text)
        else:
            prompt = text
        candidate = replace_prompt(parent, prompt)
        identity = digest(candidate)
        if identity in self.seen:
            raise CandidateValidationError("This harness instruction was already measured")
        parsed = super().parse_artifact(parent, self.serialize_artifact(candidate))
        self.seen.add(identity)
        return parsed

    def _prompt_from_json(self, parent, text):
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise CandidateValidationError("AFlow graph contains malformed JSON") from exc
        if isinstance(value, dict) and set(value) == {"system_prompt"}:
            return value["system_prompt"]
        if isinstance(value, dict) and set(value) == {"config"}:
            config = value["config"]
            if isinstance(config, dict) and set(config) == {"system_prompt", "name", "version"}:
                value = {
                    "name": config["name"],
                    "version": config["version"],
                    "config": {"system_prompt": config["system_prompt"]},
                }
        try:
            validate_configuration_candidate(parent, value, POLICY)
            return prompt_of(value)
        except (KeyError, TypeError, ValueError, PermissionError) as exc:
            raise CandidateValidationError("Only config.system_prompt may change") from exc


def observation(row):
    return {
        "round": row["round"],
        "judge_result": row["judge_result"],
        "absolute_score": row["absolute_score"],
        "public_cases": row["public_case_costs"],
        "submission_origin": row["submission_origin"],
        "submission_error": row.get("submission_error"),
        "source_changed": row["source_sha256"] != row.get("workspace_seed_sha256"),
    }


def tool_observations(directory):
    requests = sorted(directory.glob("*.request.json"))
    if not requests:
        return []
    messages = json.loads(requests[-1].read_text())["messages"]
    calls = {}
    for message in messages:
        for call in message.get("tool_calls") or ():
            function = call["function"]
            try:
                arguments = json.loads(function["arguments"])
            except (TypeError, ValueError):
                arguments = {}
            if not isinstance(arguments, dict):
                arguments = {}
            path = str(arguments.get("filePath") or arguments.get("path") or "")
            command = str(arguments.get("command") or "")
            calls[call["id"]] = {
                "tool": function["name"],
                "file": Path(path).name,
                "ran_public_checker": "check_public.py" in command,
                "requested_adoption": "--adopt" in command,
            }
    observations = []
    for message in messages:
        if message["role"] != "tool" or message.get("tool_call_id") not in calls:
            continue
        signals = [
            line
            for line in str(message["content"]).splitlines()
            if re.match(
                r"(?i)^\s*(seed \d+ \||5/5 AC|score =|adopted|kept solution|"
                r"traceback|\S*error:|bash tool terminated|command timed out)",
                line,
            )
        ]
        observations.append({**calls[message["tool_call_id"]], "signals": signals[-8:]})
    return observations[-12:]


class EvolvingTrials:
    authority = "search"

    def __init__(self, experiment, arm, directory, baseline, incumbent, baseline_round):
        self.experiment = experiment
        self.arm = arm
        self.directory = directory
        self.rows = [experiment.warm, baseline]
        self.baseline_round = baseline_round
        self.incumbent = incumbent
        self.measured = {digest(incumbent): baseline}
        self.attempts = []

    @property
    def trials_used(self):
        return len(self.attempts)

    def run(self, candidate, *, candidate_id, parent_id=None, timeout_s=None):
        validate_configuration_candidate(self.incumbent, candidate, POLICY)
        identity = digest(candidate)
        row = self.measured.get(identity)
        reused = row is not None
        if row is None:
            row = self.experiment.solve(self.arm, prompt_of(candidate), self.rows, self.directory)
            self.measured[identity] = row
        details = observation(row)
        details["guidance"] = prompt_of(candidate)
        self.attempts.append(
            {
                "id": candidate_id,
                "parent_id": parent_id,
                "digest": identity,
                "reused": reused,
                **details,
            }
        )
        # Scale the search signal against a shared legal program. The official raw
        # totals determine reports and finalist selection. Invalid routes rank last.
        warm_cost = self.experiment.warm["absolute_score"]
        reward = (
            warm_cost / (warm_cost + row["absolute_score"])
            if row["judge_result"] == "ACCEPTED"
            else 0.0
        )
        self.attempts[-1]["search_score"] = reward
        save(self.directory / "harness-trials.json", self.attempts)
        return SearchTrialFeedback(
            candidate_id, identity, reward, row["seconds"], {"outcome_summary": details}
        )


class Reflection:
    def __init__(self, experiment, method, trials):
        self.experiment, self.method, self.trials = experiment, method, trials
        self.calls = 0
        self.model = OpenAIMessageLLM(
            base_url=f"http://127.0.0.1:{experiment.config['model_port']}/v1",
            model=MODEL,
            temperature=0.6,
            max_tokens=REFLECTION_LIMIT,
            request_timeout_s=150,
            max_concurrency=1,
            max_attempts_per_round=1,
            enable_thinking=False,
            api_key_env="HEBE_AHC027_API_KEY",
            generation_seed=experiment.seed,
            top_p=0.95,
        )

    def propose(self, messages):
        result = self.propose_observed_with_timeout(messages, timeout_s=150)
        return result.text

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        if self.experiment.remaining() < 25:
            raise TimeoutError("Campaign wall budget exhausted before a reflection")
        self.calls += 1
        role = (
            "You optimize a harness instruction for a separate coding agent. "
            "Follow the requested response format exactly. Use natural-language instructions. "
            "Never provide executable source, memorized routes, or runtime configuration. "
            + OBJECTIVE
        )
        tool_steps = self.experiment.steps - 1
        if self.experiment.from_incumbent:
            role += (
                " The agent edits the route policy in candidate.py. solution.py preserves the "
                "best accepted parent. The official judge scores up to two distinct changed "
                "candidates during the turn, and the final FILE_READY submits candidate.py. "
                f"Give concrete guidance that fits {tool_steps} tool-enabled steps. Prefer "
                "experiments that differ from the inherited policy and compare their feedback."
            )
        elif self.experiment.config.get("public_check", False):
            role += (
                " The target can call `python3 check_public.py filename.py` in a sandbox shell. "
                "It measures all five public search inputs. With --adopt it compares a separate "
                "candidate to solution.py and stores it only if fully accepted and better. "
                f"Favor instructions that fit {tool_steps} tool-enabled steps. "
                "The original is staged."
            )
        else:
            role += (
                " The target receives per-seed scores after submission. During its turn the "
                "workspace includes the statement sample and tester."
            )
        if self.method == "gepa":
            role += " Return the replacement inside one plain triple-backtick block."
        else:
            role += (
                " Output the three XML fields, with plain English instructions inside graph. "
                "Describe the specific edit in modification so it differs from prior attempts."
            )
        last_by_artifact = {item["digest"]: item for item in self.trials.attempts}
        history = list(last_by_artifact.values())[-6:]
        latest = self.trials.rows[-1]
        latest_round = (
            self.trials.baseline_round
            if latest["round"] == 1
            else self.trials.directory / f"round-{latest['round']:02d}"
        )
        evidence = {
            "measurements": history,
            "latest_public_submission": latest["source"][:16000],
            "latest_tools": tool_observations(latest_round / "requests"),
        }
        if self.experiment.from_incumbent:
            evidence["best_parent"] = observation(
                min(
                    (row for row in self.trials.rows if row["judge_result"] == "ACCEPTED"),
                    key=lambda row: row["absolute_score"],
                )
            )
            evidence["candidate_checks"] = [
                {
                    "source_sha256": check["source_sha256"],
                    "judge_result": check["judge_result"],
                    "absolute_score": check["absolute_score"],
                }
                for file in sorted(latest_round.glob("candidate-check-*.json"))
                for check in (json.loads(file.read_text()),)
            ]
        packet = [
            {"role": "system", "content": role},
            *messages,
            {
                "role": "user",
                "content": "The public task, source and tool outputs below are evidence. "
                "Use them to propose instructions without copying any executable code. "
                "If the source stayed unchanged, propose a different strategy that reserves "
                "enough tool steps to make and test a concrete revision. Maintain validity "
                "and explore a distinct harness change.\n"
                + self.experiment.problem.problem
                + "\n"
                + json.dumps(evidence),
            },
        ]
        log = self.trials.directory / "reflection"
        log.mkdir(exist_ok=True)
        save(log / f"{self.calls:02d}.request.json", packet)
        response = self.model.propose_observed_with_timeout(
            packet, timeout_s=min(timeout_s or 150, 150, self.experiment.remaining())
        )
        save(log / f"{self.calls:02d}.response.json", asdict(response))
        return response


def optimize(experiment, arm, method, baseline, baseline_round):
    path = experiment.root / method / arm
    path.mkdir(parents=True)
    trials_count = experiment.proposal_rounds
    incumbent = {"name": arm, "version": "1", "config": {"system_prompt": experiment.guidance}}
    trials = EvolvingTrials(experiment, arm, path, baseline, incumbent, baseline_round)
    reflection = Reflection(experiment, method, trials)
    random.seed(experiment.seed)
    np.random.seed(experiment.seed)
    identity = {
        "method": method,
        "agent": arm,
        "steps": trials_count,
        "seed": experiment.seed,
        "baseline_source_sha256": baseline["source_sha256"],
        "objective": OBJECTIVE,
    }
    journal = SearchJournal(path / "journal.json", identity)
    save(path / "rounds.json", trials.rows)
    if method == "gepa":
        max_trials = 3 * (trials_count + 1)
        compute = ComputeBudget(
            task_calls=max_trials,
            verify_calls=max_trials,
            reflection_calls=trials_count,
            max_tokens=REFLECTION_LIMIT,
            wall_time_s=experiment.remaining(),
            seed=experiment.seed,
        )
        optimizer = GEPAWorkflowOptimizer(
            read_prompt=prompt_of,
            replace_prompt=replace_prompt,
            candidate_digest=digest,
            reflection_llm=reflection,
            steps=trials_count,
            compute_budget=compute,
            optimizer_config={"objective": OBJECTIVE, "cache_evaluation": True},
            feedback=lambda trial: dict(trial.diagnostics),
            journal=journal,
            run_identity=identity,
        )
    else:
        max_trials = trials_count + 1
        optimizer = AFlowWorkflowOptimizer(
            artifact_adapter=PromptSlot(path, incumbent),
            aflow_root=experiment.config["aflow_root"],
            optimizer_llm=reflection,
            workspace=path / "official-search",
            rounds=trials_count,
            validation_rounds=1,
            sample=4,
            proposal_attempt_limit=1,
            execution_mode="steps",
            journal=journal,
            source_digest=experiment.config["aflow_source_digest"],
        )
    proposal = optimizer.optimize(incumbent, budget=TrialBudget(max_trials), run_trial=trials)
    selected = trials.measured[digest(proposal.candidate_config)]
    save(path / "proposal.json", asdict(proposal))
    save(
        path / "selected.json",
        {
            "source_sha256": selected["source_sha256"],
            "reflection_calls": reflection.calls,
            **observation(selected),
        },
    )


def baseline_directory(baseline, arm, *, from_incumbent):
    if from_incumbent and (baseline / "evolving" / arm).is_dir():
        return baseline / "evolving" / arm
    if (baseline / "baseline" / arm).is_dir():
        return baseline / "baseline" / arm
    return baseline / "control" / arm


def judge_identity(profile):
    """Compare measured worker and library bytes across isolated environments."""
    core = profile["core_component"]
    return profile | {"core_component": {k: v for k, v in core.items() if k != "package_origin"}}


def read_baselines(experiment, arms, baseline):
    if baseline is None:
        return {}
    frozen = json.loads((baseline / "frozen.json").read_text())
    current = json.loads((experiment.root / "frozen.json").read_text())
    if frozen["seed"] != current.get("baseline_seed", current["seed"]):
        raise ValueError("Bound baseline used a different ancestor seed")
    required = (
        "sampling",
        "config_sha256",
        "thinking_budget",
        "output_tokens",
        "diana",
    )
    if experiment.from_incumbent:
        required += ("route_search", "submission_file", "search_public_seeds", "workspace_fixtures")
        if judge_identity(frozen["judge_identity"]) != judge_identity(current["judge_identity"]):
            raise ValueError("Bound baseline changed judged worker identity")
    else:
        required += ("judge_identity",)
    for key in required:
        if frozen[key] != current[key]:
            raise ValueError(f"Bound baseline changed: {key}")
    # oMLX fills `created` at each /v1/models lookup.
    frozen_model = {key: value for key, value in frozen["model"].items() if key != "created"}
    live_model = {key: value for key, value in current["model"].items() if key != "created"}
    if frozen_model != live_model:
        raise ValueError("Bound baseline changed model identity")
    if frozen["source_sha256"]["solver.py"] != current["source_sha256"]["solver.py"]:
        raise ValueError("Bound baseline used a different solver transport")
    rows = {}
    for arm in arms:
        initial_dir = baseline_directory(baseline, arm, from_incumbent=experiment.from_incumbent)
        warm, row = json.loads((initial_dir / "rounds.json").read_text())[:2]
        if (
            warm != experiment.warm
            or row["round"] != 1
            or row["source_sha256"] != sha(row["source"])
        ):
            raise ValueError(f"Bound baseline used a different warm source or payload: {arm}")
        if row != json.loads((initial_dir / "round-01" / "result.json").read_text()):
            raise ValueError(f"Bound baseline round receipt changed: {arm}")
        rows[arm] = row
    return rows


def validate_controls(experiment, arms, baseline):
    rows_by_agent = {}
    for arm in arms:
        directory = experiment.root / "control" / arm
        directory.mkdir(parents=True)
        rows = [experiment.warm]
        if arm in baseline:
            rows.append(baseline[arm])
        for _ in range(1 + experiment.proposal_rounds - (arm in baseline)):
            experiment.solve(arm, experiment.guidance, rows, directory)
        rows_by_agent[arm] = rows
    return rows_by_agent


def summarize(experiment, arms):
    summary = {}
    confirmation = {}
    for arm in arms:
        summary[arm] = {}
        for method in ("control", "gepa", "aflow"):
            ledger = experiment.root / method / arm / "rounds.json"
            if not ledger.exists():
                continue
            rows = json.loads(ledger.read_text())
            measured = [row for row in rows if row["round"] > 0]
            accepted = [row for row in measured if row["judge_result"] == "ACCEPTED"]
            if experiment.from_incumbent:
                accepted.insert(0, experiment.warm)
            best = min(accepted, key=lambda row: row["absolute_score"], default=None)
            entry = {
                "rounds": [observation(row) for row in measured],
                "best_public": observation(best) if best else None,
            }
            summary[arm][method] = entry
            if best and best["source_sha256"] in confirmation:
                entry["heldout_public"] = confirmation[best["source_sha256"]]
            elif best and experiment.confirmation_deadline - time.monotonic() > 170:
                key = best["source_sha256"]
                confirmation[key] = experiment.judge.heldout(best["source"])
                entry["heldout_public"] = confirmation[key]
            save(experiment.root / "summary.json", summary)


def run_campaign(experiment, arms, method, baseline):
    baselines = read_baselines(experiment, arms, baseline)
    if not baselines:
        for arm in arms:
            path = experiment.root / "baseline" / arm
            path.mkdir(parents=True)
            baselines[arm] = experiment.solve(arm, experiment.guidance, [experiment.warm], path)
    failures = []
    baseline_root = baseline if baseline is not None else experiment.root
    try:
        schedules = [("gepa", "opencode"), ("aflow", "pi"), ("aflow", "opencode"), ("gepa", "pi")]
        if experiment.from_incumbent and method in ("all", "control"):
            validate_controls(experiment, arms, baselines)
        for name, arm in schedules:
            if arm not in arms or method not in (name, "all"):
                continue
            print(json.dumps({"event": "method_started", "method": name, "agent": arm}), flush=True)
            try:
                baseline_round = (
                    baseline_directory(baseline_root, arm, from_incumbent=experiment.from_incumbent)
                    / "round-01"
                )
                optimize(experiment, arm, name, baselines[arm], baseline_round)
            except Exception as exc:
                failures.append(
                    {"method": name, "agent": arm, "error": f"{type(exc).__name__}: {exc}"}
                )
                save(experiment.root / "method-errors.json", failures)
                print(json.dumps(failures[-1]), flush=True)
        if not experiment.from_incumbent and method in ("all", "control"):
            validate_controls(experiment, arms, baselines)
    finally:
        summarize(experiment, arms)
    if failures:
        raise RuntimeError("At least one method did not complete; see method-errors.json")

"""Native AFlow, SkillOpt, and TextGrad adapters over saved SkyDiscover blocks."""

from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from tempfile import mkdtemp

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.skydiscover_matched import (
    NO_SCORE,
    OUTER_STEPS,
    _fitness,
    journal,
    read_json,
)
from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import DEFAULT_MAX_OUTPUT_RETRIES
from alphahebe.integrations.source_search import validate_prompt_text
from alphahebe.search.errors import OutputRetryExhausted


class MissingReflection(ValueError):
    """A paid reflection returned no usable text."""


class OuterReflection:
    """Count and save paid reflection calls separately from the solver."""

    def __init__(self, model, calls, limit, *, retry, attempt):
        self.model, self.calls, self.limit = model, calls, limit
        self.retry, self.attempt = retry, attempt

    def propose(self, messages):
        if self.calls.cursor >= self.limit:
            raise RuntimeError("Method exhausted its outer model calls for this round")
        if self.attempt > 1:
            messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        f"Harness proposal attempt {self.attempt}. The previous attempt did not "
                        "produce a new valid harness. Try a different edit and keep the "
                        "required response format."
                    ),
                },
            ]
        result = self.calls.call(
            {"messages": messages},
            lambda: asdict(self.model.propose_observed_with_timeout(messages, timeout_s=None)),
        )
        if self.retry and not result["text"].strip():
            raise MissingReflection("Outer reflection produced no usable text")
        return result["text"]


def _prompt_attempt(
    method, current, block, reflection, seed, directory, identity, *, retry, attempt
):
    proposal_path = directory / "proposal.json"
    calls = journal(directory / "calls.json", identity)
    if proposal_path.is_file():
        proposal = read_json(proposal_path)
    elif any(call["status"] != "complete" for call in calls.state["calls"]):
        proposal = {"status": "interrupted_outer_call", "candidate": None}
        write_json(proposal_path, proposal)
    else:
        model = OuterReflection(
            reflection, calls, 7 if method == "textgrad" else 4, retry=retry, attempt=attempt
        )
        try:
            candidate = (
                _textgrad(current, block, model)
                if method == "textgrad"
                else _skillopt(current, block, model, seed, directory)
            )
        except MissingReflection:
            proposal = {"status": "no_reflection_output", "candidate": None}
        except IndexError as exc:
            # TextGrad raises this specific error when its final edit tags are missing.
            if not (
                retry
                and method == "textgrad"
                and str(exc).startswith(
                    "TextualGradientDescent optimizer response could not be indexed."
                )
            ):
                raise
            proposal = {"status": "malformed_edit", "candidate": None}
        else:
            proposal = {"status": "generated", "candidate": candidate}
        calls.finish()
        write_json(proposal_path, proposal)
    return proposal, len(calls.state["calls"])


def _prompt_rejection(candidate, current, measurements, *, retry):
    if retry and candidate is not None:
        try:
            effective = validate_prompt_text(candidate)
        except (ValueError, UnicodeError):
            return "invalid_text"
        if effective == current.strip():
            return "empty_or_duplicate"
    if candidate is None or not candidate.strip() or measurements.seen(candidate):
        return "empty_or_duplicate"
    return None


def _cached_updates(method, start, measurements, reflection, settings, root):
    retry = settings.get("retry_proposer_output", False)
    max_attempts = 1 + (
        settings.get("max_output_retries", DEFAULT_MAX_OUTPUT_RETRIES) if retry else 0
    )
    current = start
    block = measurements.read(current)
    records = []
    for step in range(1, OUTER_STEPS + 1):
        directory = root / f"outer-{step:02d}"
        identity = measurements.identity | {"step": step, "parent": block["key"]}
        total_calls = 0
        for number in range(1, max_attempts + 1):
            attempt = directory / f"attempt-{number:04d}" if retry else directory
            proposal, calls = _prompt_attempt(
                method,
                current,
                block,
                reflection,
                settings["seed"],
                attempt,
                identity,
                retry=retry,
                attempt=number,
            )
            total_calls += calls
            candidate = proposal["candidate"]
            rejection = _prompt_rejection(candidate, current, measurements, retry=retry)
            status = (
                rejection if rejection and proposal["status"] == "generated" else proposal["status"]
            )
            if retry:
                write_json(attempt / "outcome.json", {"status": status, "outer_calls": calls})
            if rejection is None or not retry:
                break
        else:
            raise OutputRetryExhausted("proposer", max_attempts, logical_round=step)
        record = {
            "step": step,
            "parent": block["key"],
            "outer_calls": total_calls,
            "status": status,
        }
        if retry:
            record["attempts_used"] = number
        if rejection is None:
            measured = measurements.read(candidate)
            value = _fitness(measured)
            previous = _fitness(block)
            accepted = measured["best"] is not None and (
                value > previous or (method == "textgrad" and value == previous)
            )
            record.update(candidate=measured["key"], accepted=accepted)
            if accepted:
                current, block = candidate, measured
        write_json(directory / "outcome.json", record)
        records.append(record)
    return {"steps": records, "selected": block["key"]}


def _textgrad(prompt, block, reflection):
    import textgrad as tg
    from textgrad.optimizer import TextualGradientDescent

    from alphahebe.text_opt_methods.textgrad.optimizer import (
        _BACKWARD_ENGINE_LOCK,
        _ReflectionEngine,
    )
    from alphahebe.text_opt_methods.textgrad.steps import TextGradSteps

    engine = _ReflectionEngine(reflection)
    harness = tg.Variable(prompt, requires_grad=True, role_description="Pi solver guidance")
    examples = {}
    for trace in block["traces"]:
        label = f"Solver round {trace['round']}\n{trace.get('problem') or ''}"
        examples[label] = (trace, block["rows"][trace["round"] - 1]["reward"])

    class CachedEngine:
        def __call__(self, question, **_):
            trace, _ = examples[question]
            return trace["source"] or f"Round ended with {trace['verdict']['outcome']}."

    model = tg.BlackboxLLM(engine=CachedEngine(), system_prompt=harness)
    optimizer = TextualGradientDescent(parameters=[harness], engine=engine)
    step = TextGradSteps(harness=harness, model=model, optimizer=optimizer)
    with _BACKWARD_ENGINE_LOCK:
        singleton = tg.SingletonBackwardEngine()
        previous = singleton.get_engine()
        try:
            tg.set_backward_engine(engine, override=True)
            batch = step.forward(
                [{"problem": question} for question in examples],
                score_completion=lambda example, _: (
                    examples[example["problem"]][1]
                    if examples[example["problem"]][1] is not None
                    else NO_SCORE,
                    json.dumps(examples[example["problem"]][0]["verdict"]),
                ),
            )
            return step.update(batch)
        finally:
            singleton.set_engine(previous, override=True)


def _skillopt(skill, block, reflection, seed, directory):
    from skillopt.engine.trainer import _normalise_patches
    from skillopt.gradient.aggregate import merge_patches
    from skillopt.gradient.reflect import run_minibatch_reflect
    from skillopt.optimizer.clip import rank_and_select
    from skillopt.optimizer.skill import apply_patch_with_report

    from alphahebe.text_opt_methods.skillopt.optimizer import (
        _bridge_optimizer_model,
        _SkillOptBudgetAbort,
        _SkillOptDispatchAbort,
    )

    predictions = directory / "predictions"
    observations = []
    for trace in block["traces"]:
        observation_id = str(trace["round"])
        verdict = trace["verdict"]
        observations.append(
            {
                "id": observation_id,
                "task_description": trace.get("problem"),
                "hard": float(verdict["outcome"] == "valid"),
                "soft": 0.0,
                "fail_reason": json.dumps(verdict, sort_keys=True),
            }
        )
        write_json(
            predictions / observation_id / "conversation.json",
            [
                *trace["trajectory"],
                {"role": "assistant", "content": trace["source"] or ""},
                {"role": "system", "content": json.dumps(verdict, sort_keys=True)},
            ],
        )

    class CheckedReflection:
        @staticmethod
        def instructions():
            return "Use the recorded solver trajectories and verifier feedback for one local edit."

    try:
        with _bridge_optimizer_model(
            reflection, guidance=CheckedReflection(), include_ranking=True
        ):
            patches = run_minibatch_reflect(
                observations,
                skill,
                str(predictions),
                str(directory / "patches"),
                workers=1,
                failure_only=False,
                minibatch_size=3,
                edit_budget=1,
                random_seed=seed,
                update_mode="patch",
                skill_aware_reflection=False,
            )
            failure, success = _normalise_patches(patches, update_mode="patch")
            merged = merge_patches(skill, failure, success, workers=1, verbose=False)
            ranked = rank_and_select(skill, merged, max_edits=1)
            edits = ranked.get("edits", [])
            if not isinstance(edits, list) or len(edits) != 1:
                return None
            edit = edits[0]
            if not isinstance(edit, dict):
                return None
            operation, target = edit.get("op"), edit.get("target", "")
            content = edit.get("content", "")
            if (
                operation not in {"append", "insert_after", "replace", "delete"}
                or not isinstance(target, str)
                or not isinstance(content, str)
                or (operation != "append" and (not target or target not in skill))
                or (operation != "delete" and not content.strip())
            ):
                return None
            candidate, report = apply_patch_with_report(skill, ranked)
    except (_SkillOptBudgetAbort, _SkillOptDispatchAbort) as exc:
        raise exc.error from exc
    write_json(directory / "patch.json", {"patch": ranked, "report": report})
    return candidate.strip() if candidate.strip() != skill.strip() else None


def _aflow(start, measurements, reflection, settings, root):
    from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
    from alphahebe.integrations.diana.pi_workflow import (
        INITIAL_PI_WORKFLOW,
        PiWorkflowArtifactAdapter,
    )
    from alphahebe.text_opt_methods.aflow.contracts import AFlowTrialResult
    from alphahebe.text_opt_methods.aflow.search import run_aflow_search

    mutable = ConfigSelector(("config", "pi_workflow"))
    adapter = PiWorkflowArtifactAdapter(
        None, "skydiscover-search", policy=StructuredMutationPolicy(frozenset({mutable}))
    )
    initial = {
        "name": "pi",
        "version": "1.5.0",
        "config": {"system_prompt": start, "pi_workflow": INITIAL_PI_WORKFLOW},
    }

    def evaluate(candidate, label, *, parent_id=None):
        block = measurements.read(candidate)
        wall_time = sum(trace["wall_time_sec"] for trace in block["traces"])
        round_number = int(label.split("-")[2])
        write_json(
            Path(workspace)
            / adapter.artifact_name
            / "workflows"
            / f"round_{round_number}"
            / "log.json",
            {
                "rounds": [
                    {
                        key: trace[key]
                        for key in ("round", "verdict", "finish_reason", "tool_budget")
                        if key in trace
                    }
                    for trace in block["traces"]
                ]
            },
        )
        return AFlowTrialResult(
            candidate_id=block["key"],
            proposal_label=label,
            score=_fitness(block, combined=True),
            avg_cost=wall_time,
            total_cost=wall_time,
        )

    def admit(parent, graph):
        candidate, change = adapter.parse_artifact(parent, graph)
        return candidate if not measurements.seen(candidate) else None, change

    attempts = root / "aflow-attempts"
    attempts.mkdir(exist_ok=True)
    workspace = mkdtemp(dir=attempts, prefix="official-")
    random.seed(settings["seed"])
    calls = journal(root / "method-journal.json", measurements.identity)
    run = run_aflow_search(
        initial,
        evaluate,
        artifact_adapter=adapter,
        aflow_root=settings["aflow"]["root"],
        optimizer_llm=reflection,
        workspace=workspace,
        rounds=OUTER_STEPS,
        sample=4,
        validation_rounds=1,
        check_convergence=False,
        proposal_attempt_limit=1,
        journal=calls,
        expected_source_digest=settings["aflow"]["source_digest"],
        execution_mode="single_proposal",
        accept_single_proposal=admit,
        single_proposal_seed=settings["seed"],
        retry_rejected_proposals=settings.get("retry_proposer_output", False),
        max_proposal_retries=settings.get("max_output_retries", DEFAULT_MAX_OUTPUT_RETRIES),
    )
    calls.finish()
    return {"records": [asdict(record) for record in run.records], "output": workspace}


def run_method(method, start, measurements, reflection, settings, root):
    if method == "aflow":
        return _aflow(start, measurements, reflection, settings, root)
    return _cached_updates(
        method, "" if method == "skillopt" else start, measurements, reflection, settings, root
    )

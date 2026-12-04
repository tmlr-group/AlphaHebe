"""Evolve solutions with an immutable Pi harness using Diana's public components.

Search feedback is public and bounded. A final audit score never returns to
Pi or selects another candidate. This fresh-run workflow has no recovery path.
"""

from __future__ import annotations

import copy
import json
import math
import os
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.runtime.native import validate_target_config
from alphahebe.integrations.diana.runtime.provenance import implementation_identity, verify_runtime
from alphahebe.workflows.baselines.dispatch import prepare_plan
from alphahebe.workflows.baselines.runner import (
    _agent_material,
    _benchmark_config,
    _scorer_config,
)
from alphahebe.workflows.baselines.unified import write_plan


def prepare_solution(plan, *, rounds, apollo_python=None, apollo_digest=None):
    """Validate configuration only; do not load tasks or create an agent."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("solution rounds must be a positive integer")
    route, spec = prepare_plan(plan)
    if route != "legacy" or spec.algorithm.name != "none" or spec.harness.name != "pi":
        raise ValueError("Fixed solution evolution requires method=none and harness=pi")
    if spec.benchmark.ale_feedback is not None:
        raise ValueError("solution rounds and benchmark.ale_feedback have separate owners")
    if spec.benchmark.num_samples != 1 or spec.benchmark.max_concurrent != 1:
        raise ValueError("Fixed solution uses one sample per round and serial tasks")
    if spec.benchmark.timeout_seconds is not None:
        raise ValueError(
            "Set benchmark.timeout_seconds=null; fixed solution uses the harness/scorer deadlines"
        )
    material = _agent_material(spec)
    if {"workspace_output_file", "tool_session", "training"} & material["config"].keys():
        raise ValueError("Fixed solution evolution owns tool bindings and response submissions")
    if spec.benchmark.scorer_config.get("submission_source", "response") != "response":
        raise ValueError("Fixed solution evolution requires response source submissions")
    validate_target_config(material)
    tools = None
    if (apollo_python is None) != (apollo_digest is None):
        raise ValueError("Apollo requires both an interpreter and measured package digest")
    if apollo_python is not None:
        from alphahebe.integrations.apollo.tools import ApolloPiTools

        tools = ApolloPiTools(
            {"python": str(apollo_python), "package_sha256": apollo_digest},
            max_calls=material["config"].get("max_tool_calls", 16),
            timeout_s=material["config"].get("timeout", 600),
        )
        # The provider's own configuration validator also checks MCP composition.
        with TemporaryDirectory(prefix="hebe-apollo-preflight-") as workspace:
            validate_target_config(
                {
                    **material,
                    "config": {**material["config"], "tool_session": tools.session(workspace)},
                }
            )
    settings = {
        "route": "fixed_solution",
        "rounds_per_task": rounds,
        "harness": material,
        "benchmark": spec.benchmark.name,
        "search_config": _benchmark_config(spec, "search"),
        "promotion_config": _benchmark_config(spec, "promotion"),
        "public_scorer": _scorer_config(spec, "search"),
        "final_scorer": _scorer_config(spec, "promotion"),
        "selection": "maximize public score; retain earlier candidate on ties",
        "apollo": tools.identity if tools else None,
    }
    return spec, settings, tools


def _feedback(result):
    """Exclude expected answers, rationale, private bindings and arbitrary metadata."""
    if result.correct is not None and type(result.correct) is not bool:
        raise ValueError("Diana returned an invalid correctness verdict")
    score = result.score
    if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise ValueError("Diana returned a non-finite solution score")
    return {"score": score, "correct": result.correct}


def _evolve(task, benchmark, scorer, solver, *, rounds, output, tools=None):
    from alphadiana.harness.pi.agent import PiAgent

    best = None
    best_score = -math.inf
    best_feedback = None
    previous = None
    previous_feedback = None
    for slot in range(rounds):
        public = benchmark.public_task(task)
        if public.ground_truth is not None:
            raise ValueError("Diana must supply a public task without ground truth")
        problem = public.problem
        if previous is not None:
            source = previous.raw_output or previous.answer or ""
            problem += (
                "\n\nImprove this previous solution using only the public feedback below. "
                "Return the complete revised program.\nPrevious solution:\n"
                + str(source)
                + "\nPublic feedback:\n"
                + json.dumps(previous_feedback, sort_keys=True)
            )
        public = replace(public, problem=problem)
        with (
            TemporaryDirectory(prefix="hebe-solution-tools-")
            if tools
            else nullcontext() as workspace
        ):
            material = copy.deepcopy(solver)
            if tools:
                material["tool_session"] = tools.session(workspace)
                public = replace(
                    public,
                    metadata={
                        **public.metadata,
                        "mcp_tool_grants": list(tools.identity["tool_ids"]),
                    },
                )
            agent = PiAgent()
            try:
                agent.setup(material)
                response = agent.solve(public)
            finally:
                agent.teardown()
            if tools:
                tools.check_receipt(response.metadata)
        result = scorer.score(task, response)
        feedback = _feedback(result)
        write_json(
            output / f"round-{slot:04d}.json",
            {"response": asdict(response), "public_feedback": feedback},
        )
        score = feedback["score"]
        if result.correct is not False and score is not None and score > best_score:
            best, best_score, best_feedback = response, score, feedback
        previous, previous_feedback = (best or response), (best_feedback or feedback)
    if best is None:
        raise RuntimeError("No valid scored solution; no final evaluation was dispatched")
    return best, best_feedback


def run_solution(plan, spec, settings, tools, output, *, scorer_preflight=None):
    """Create a fresh frozen run and use only public scores for solution selection."""
    from alphadiana.benchmarks.registry import BenchmarkRegistry
    from alphadiana.scorer.registry import ScorerRegistry

    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Fixed solution requires a fresh output directory")
    runtime = verify_runtime()
    from alphahebe.integrations.diana.runtime.worker import (
        _canonical_benchmark_bindings,
        _require_canonical_bindings,
    )

    name = spec.benchmark.name
    bindings = _canonical_benchmark_bindings({"benchmark_name": name, "scorer_name": name})
    if len(bindings) != 2:
        raise ValueError("Solution evaluation requires canonical Diana benchmark/scorer providers")
    _require_canonical_bindings(bindings)
    benchmark_type = BenchmarkRegistry.get(name)
    scorer_type = ScorerRegistry.get(name)
    search_benchmark, final_benchmark = benchmark_type(), benchmark_type()
    tasks = search_benchmark.load_tasks(copy.deepcopy(settings["search_config"]))
    final_tasks = final_benchmark.load_tasks(copy.deepcopy(settings["promotion_config"]))
    search_ids = [task.task_id for task in tasks]
    final_ids = [task.task_id for task in final_tasks]
    if (
        not tasks
        or len(set(search_ids)) != len(tasks)
        or set(search_ids) != set(final_ids)
        or len(final_ids) != len(set(final_ids))
    ):
        raise ValueError("Search and final task inventories must be nonempty, unique and agree")
    final_tasks = {task.task_id: task for task in final_tasks}
    key = os.environ.get(spec.model.api_key_env)
    if not key:
        raise ValueError("Set the model credential environment variable before execution")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    # A preflight receipt must not pre-create or overwrite the fresh run directory.
    if scorer_preflight is not None:
        write_json(output / "scorer-preflight.json", scorer_preflight)
    write_plan(plan, output)
    write_json(
        output / "execution-plan.json",
        settings | {"runtime": runtime, "implementation": implementation_identity()},
    )
    solver = copy.deepcopy(settings["harness"]["config"])
    solver["api_key"] = key
    search, final = scorer_type(), scorer_type()
    rows = []
    try:
        search.setup(copy.deepcopy(settings["public_scorer"]))
        final.setup(copy.deepcopy(settings["final_scorer"]))
        for task in tasks:
            search.validate_task(task)
            final.validate_task(final_tasks[task.task_id])
        for task in tasks:
            # Use numeric directories; benchmark-controlled IDs are never filesystem paths.
            task_output = output / "private" / f"task-{len(rows):04d}"
            response, public = _evolve(
                task,
                search_benchmark,
                search,
                solver,
                rounds=settings["rounds_per_task"],
                output=task_output,
                tools=tools,
            )
            measured = final.score(final_tasks[task.task_id], response)
            write_json(task_output / "selected.json", {"response": asdict(response)})
            rows.append(
                {"task_id": task.task_id, "public_selection": public, "final": _feedback(measured)}
            )
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "error_type": type(error).__name__})
        raise
    finally:
        try:
            search.teardown()
        finally:
            final.teardown()
    report = {
        "method": "naive",
        "harness": "fixed_apollo_pi" if tools else "fixed_pi",
        "status": "complete",
        "tasks": rows,
    }
    write_json(output / "experiment.json", report)
    write_json(output / "status.json", {"status": "complete"})
    return report

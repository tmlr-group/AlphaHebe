"""Checkpointed, sequential solver rounds for the matched SkyDiscover protocol."""

from __future__ import annotations

import fcntl
import json
import math
import re
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.runtime.native import native_harness
from alphahebe.integrations.diana.runtime.provenance import implementation_identity, verify_runtime
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from examples.text_opt_methods.harness_optimization._identity import experiment_source_digest

DEFAULT_MAX_OUTPUT_RETRIES = 10
REVISION = "700711ec4c37d0be677456f66d38461310c0bcf8"
METRICS = {
    "circle_packing": ("sum_radii", 1),
    "third_autocorr_ineq": ("c3", -1),
    "sums_diffs_finite_sets": ("c6_bound", 1),
}
SUBMISSION = re.compile(r"```python\n(.*?)```", re.DOTALL)
C6_ORIGINAL = "2f48310e5e50255edf21c361adecff389f2b68477fe8eab97b559a5b416283be"
C6_REPAIRED = "8fd020590046adc050919c0655f659fc7534b210ac0bc6c10f5d707d430cfc63"


def _sha(source: str) -> str:
    return sha256(source.encode()).hexdigest()


def _solve_attempt(folder, planned, source, solve, judge, *, reclaim_interrupted=None):
    dispatch = folder / "dispatch.json"
    generation = folder / "generation.json"
    verdict = folder / "verdict.json"
    if dispatch.exists():
        saved = json.loads(dispatch.read_text())
        if any(saved[key] != value for key, value in planned.items()):
            raise ValueError("Saved SkyDiscover continuation does not match the incumbent")
        if reclaim_interrupted is not None and not generation.exists() and not verdict.exists():
            reclaim_interrupted(saved["execution_id"])
    else:
        if generation.exists() or verdict.exists():
            raise ValueError("Saved SkyDiscover outcome has no dispatch")
        execution_id = uuid4().hex
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_json(dispatch, planned | {"execution_id": execution_id})
        write_json(generation, solve(source, planned["feedback"], execution_id))
    submission = json.loads(generation.read_text())["source"] if generation.exists() else None
    if not verdict.exists():
        if submission:
            result = judge(submission)
        else:
            # A dispatch without a saved generation may already have reached Pi.
            outcome = "no_submission" if generation.exists() else "interrupted_dispatch"
            result = {"reward": None, "feedback": {"outcome": outcome}}
        write_json(verdict, result | {"source_sha256": _sha(submission) if submission else None})
    result = json.loads(verdict.read_text())
    if result["source_sha256"] != (_sha(submission) if submission else None) or (
        result["reward"] is not None and not submission
    ):
        raise ValueError("Saved source differs from the SkyDiscover judge receipt")
    return submission, result


def _retry_solve(folder, planned, source, solve, judge, *, reclaim_interrupted, max_output_retries):
    """A logical solve earns a receipt only after a verified submission."""
    verdict = folder / "verdict.json"
    accepted = json.loads(verdict.read_text()) if verdict.is_file() else None
    max_attempts = max_output_retries + 1
    for number in range(1, max_attempts + 1):
        attempt = folder / f"attempt-{number:04d}"
        if accepted is not None and (
            number > accepted["attempts_used"] or not (attempt / "verdict.json").is_file()
        ):
            raise ValueError("Saved SkyDiscover round is missing a solver attempt")
        submission, result = _solve_attempt(
            attempt, planned, source, solve, judge, reclaim_interrupted=reclaim_interrupted
        )
        if result["reward"] is not None:
            result = result | {"attempts_used": number}
            if accepted is None:
                write_json(verdict, result)
            elif accepted != result:
                raise ValueError("Saved SkyDiscover round differs from the accepted attempt")
            return submission, result
        planned = planned | {"feedback": result["feedback"] | {"next_attempt": number + 1}}
    raise OutputRetryExhausted("solver", max_attempts, logical_round=planned["round"])


def _rounds(
    root,
    binding,
    seed,
    slots,
    solve,
    judge,
    *,
    retry_solver_output=False,
    max_output_retries=DEFAULT_MAX_OUTPUT_RETRIES,
    reclaim_interrupted=None,
):
    """Resume judged rounds or an exact saved submission without re-dispatching Pi."""
    identity = {"binding": binding, "seed_sha256": _sha(seed), "solver_rounds": slots}
    if retry_solver_output:
        identity.update(retry_solver_output=True, max_output_retries=max_output_retries)
    manifest = root / "measurement.json"
    if manifest.exists():
        if digest(json.loads(manifest.read_text())) != digest(identity):
            raise ValueError("Saved SkyDiscover measurement has a different binding")
    else:
        write_json(manifest, identity)
    retry_options = {"max_output_retries": max_output_retries} if retry_solver_output else {}
    execute = _retry_solve if retry_solver_output else _solve_attempt
    rows = []
    incumbent = None
    for number in range(1, slots + 1):
        folder = root / f"solve-{number:02d}"
        source = incumbent["source"] if incumbent is not None else seed
        previous = incumbent["verdict"] if incumbent is not None else (rows[-1] if rows else None)
        previous = previous.get("feedback") if previous is not None else None
        planned = {"round": number, "input_sha256": _sha(source), "feedback": previous}
        submission, result = execute(
            folder,
            planned,
            source,
            solve,
            judge,
            reclaim_interrupted=reclaim_interrupted,
            **retry_options,
        )
        rows.append(result)
        reward = result["reward"]
        if reward is None:
            continue
        if incumbent is None or reward > incumbent["verdict"]["reward"]:
            incumbent = {"source": submission, "round": number, "verdict": result}
    return rows, incumbent


def _task_seed(task, sky_root):
    original = (sky_root / task.metadata["initial_program"]).read_text(encoding="utf-8")
    if _sha(original) != task.metadata["initial_digest"]:
        raise ValueError("SkyDiscover seed differs from the loaded task")
    seed_block = f"\n\n```python\n{original}\n```"
    if not task.problem.endswith(seed_block):
        raise ValueError("Expected the original SkyDiscover Python seed in the public prompt")
    seed = original
    if task.metadata["problem_id"] == "sums_diffs_finite_sets":
        if _sha(original) != C6_ORIGINAL:
            raise ValueError("Unrecognized SkyDiscover C6 starting program")
        seed = original.replace("import tqdm\n", "").replace(
            'tqdm.tqdm(range(hypers.num_search_steps), desc="Annealing Progress")',
            "range(hypers.num_search_steps)",
        )
        if _sha(seed) != C6_REPAIRED:
            raise ValueError("C6 dependency-only seed repair does not match its verified digest")
    return task.problem.removesuffix(seed_block), seed


def _judge(task, scorer, metric, direction, source):
    from alphadiana.benchmarks.evox_problems import EvoXEvaluationError
    from alphadiana.harness.base import AgentResponse

    response = AgentResponse(answer=source, raw_output=f"```python\n{source}\n```")
    try:
        result = scorer.score(task, response)
    except EvoXEvaluationError as exc:
        evidence = exc.partial_response.metadata.get("evox_evaluation", {})
        if not evidence.get("timed_out"):
            raise
        return {
            "reward": None,
            "feedback": {"outcome": "invalid", "candidate_error": "official verifier timeout"},
            "judge": evidence,
        }
    metrics = result.metadata.get("metrics", {})
    value = metrics.get(metric)
    valid = result.correct
    if valid and (type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError(f"Valid SkyDiscover submission lacks finite {metric}")
    feedback = {
        "outcome": "valid" if valid else "invalid",
        "raw_metric": value if valid else None,
        "metrics": metrics,
    }
    if error := result.metadata.get("candidate_error"):
        feedback["candidate_error"] = error
    return {
        "reward": direction * value if valid else None,
        "feedback": feedback,
        "judge": result.metadata,
    }


def _solve(
    agent,
    public_task,
    problem,
    source,
    feedback,
    execution_id,
    *,
    retry_solver_output,
    apollo_tools=None,
):
    prompt = f"{problem}\n\n```python\n{source}\n```"
    if feedback is not None:
        prompt += f"\n\nPrevious verifier feedback:\n{json.dumps(feedback, sort_keys=True)}"
    metadata = {"execution_id": execution_id}
    if apollo_tools is not None:
        metadata["mcp_tool_grants"] = list(apollo_tools.identity["tool_ids"])
    task = replace(public_task, problem=prompt, metadata=metadata)
    try:
        response = agent.solve(task)
    except RuntimeError as exc:
        # Diana treats a normal stop with blank text as a protocol error.
        response = getattr(exc, "partial_response", None)
        evidence = getattr(response, "response_json", None)
        payload = evidence.get("native_partial_response") if isinstance(evidence, dict) else None
        if not (
            retry_solver_output
            and getattr(exc, "error_type", None) == "native_harness_protocol"
            and getattr(exc, "cause_type", None) == "ValueError"
            and isinstance(payload, dict)
            and payload.get("finish_reason") in {"stop", "completed"}
            and isinstance(payload.get("answer"), str)
            and not payload["answer"].strip()
        ):
            raise
        receipt = payload.get("response_json")
        budget = receipt.get("tool_budget") if isinstance(receipt, dict) else None
    else:
        budget = response.response_json.get("tool_budget")
    if not isinstance(budget, dict) or budget.get("max_tool_calls") != 16:
        raise RuntimeError("Pi did not return the trusted 16-tool budget receipt")
    if apollo_tools is not None:
        apollo_tools.check_receipt(response.metadata)
    text = response.raw_output or response.answer or ""
    match = SUBMISSION.search(text)
    return {
        "source": (match[1].strip() or None) if match else None,
        "response": asdict(response),
        "problem": prompt,
    }


class SkyDiscoverMeasurement:
    """One bound benchmark, common seed, and isolated native Pi configuration."""

    def __init__(
        self,
        *,
        task_id,
        repository,
        solver,
        api_key,
        retry_solver_output=False,
        max_output_retries=DEFAULT_MAX_OUTPUT_RETRIES,
        apollo_pi=None,
    ):
        from alphadiana.benchmarks.evox_problems import EvoXProblemsBenchmark, EvoXProblemsScorer

        provider = verify_runtime()
        if (
            not api_key
            or {
                "api_key",
                "candidate_root",
                "candidate_entry",
                "candidate_digest",
                "pi_workflow",
                "skill_folder",
                "tool_session",
                "_execution_id",
            }
            & solver.keys()
        ):
            raise ValueError("Bind credentials and optimizer artifacts separately from the solver")
        required = {
            "runtime": "podman",
            "network_isolation": True,
            "max_tool_calls": 16,
            "max_turns": 18,
            "timeout": None,
        }
        if any(key not in solver or solver[key] != value for key, value in required.items()):
            raise ValueError("Expected the matched SkyDiscover isolated Pi budget")
        native_harness().validate_config(solver, harness="pi")
        self.metric, self.direction = METRICS[task_id]
        self.solver = dict(solver)
        self.apollo_tools = None
        if apollo_pi is not None:
            from .apollo_pi import ApolloPiTools

            self.apollo_tools = ApolloPiTools(apollo_pi)
        self.retry_solver_output = retry_solver_output
        self.max_output_retries = max_output_retries
        self.api_key = api_key
        repository = Path(repository).resolve()
        path = f"benchmarks/math/{task_id}"
        benchmark = EvoXProblemsBenchmark()
        (self.task,) = benchmark.load_tasks(
            {
                "repository_path": str(repository),
                "revision": REVISION,
                "problems": [{"id": task_id, "path": path, "evaluator": f"{path}/evaluator"}],
            }
        )
        self.problem, self.seed = _task_seed(self.task, repository)
        if task_id == "third_autocorr_ineq":
            self.problem += (
                "\n\nMinimize raw C3. The verifier's combined_score is an inverse reward, "
                "so it is maximized. This overrides any conflicting scoring direction above."
            )
        self.public_task = benchmark.public_task(self.task)
        self.binding = {
            "task": asdict(self.task),
            "solver": self.solver,
            "diana": provider,
            "implementation": implementation_identity()
            | {"experiment_code_digest": experiment_source_digest(Path(__file__).parent)},
        }
        if self.apollo_tools is not None:
            self.binding["apollo_pi"] = self.apollo_tools.identity
        self.scorer = EvoXProblemsScorer()
        self.scorer.setup({})

    def judge(self, source):
        return _judge(self.task, self.scorer, self.metric, self.direction, source)

    def measure(self, root, *, slots, prompt=None, extension=None):
        from alphadiana.harness.pi.agent import PiAgent

        harness = {"prompt": prompt, "extension": extension}
        with ExitStack() as stack:
            material = self.solver | stack.enter_context(_extension_binding(extension))
            if self.apollo_tools is not None:
                workspace = stack.enter_context(TemporaryDirectory(prefix="sky-apollo-tools-"))
                material["tool_session"] = self.apollo_tools.session(workspace)
            if prompt is not None:
                material["system_prompt"] = prompt
            material["api_key"] = self.api_key
            shared_agent = None
            if not self.retry_solver_output:
                shared_agent = PiAgent()
                shared_agent.setup(material)

            def solve(source, feedback, execution_id):
                agent = shared_agent
                if agent is None:
                    # Label each disposable container with the journaled attempt ID.
                    agent = PiAgent()
                    agent.setup(material | {"_execution_id": execution_id})
                try:
                    return _solve(
                        agent,
                        self.public_task,
                        self.problem,
                        source,
                        feedback,
                        execution_id,
                        retry_solver_output=self.retry_solver_output,
                        apollo_tools=self.apollo_tools,
                    )
                finally:
                    if shared_agent is None:
                        agent.teardown()

            try:
                return _rounds(
                    root,
                    self.binding | {"harness": harness},
                    self.seed,
                    slots,
                    solve,
                    self.judge,
                    retry_solver_output=self.retry_solver_output,
                    max_output_retries=self.max_output_retries,
                    reclaim_interrupted=(
                        native_harness().cleanup_podman_execution
                        if self.retry_solver_output
                        else None
                    ),
                )
            finally:
                if shared_agent is not None:
                    shared_agent.teardown()


@contextmanager
def _extension_binding(source):
    if source is None:
        yield {}
        return
    with TemporaryDirectory(prefix="sky-pi-extension-") as temporary:
        workspace = Path(temporary)
        workspace.chmod(0o755)
        candidate = workspace / "candidate.ts"
        candidate.write_text(source, encoding="utf-8")
        candidate.chmod(0o644)
        yield {
            "candidate_root": str(workspace),
            "candidate_entry": candidate.name,
            "candidate_digest": native_harness().tree_digest(workspace),
        }


@contextmanager
def run_owner(output):
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (output / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield output


def summarize(output, *, task_id, method, measurement, rows, best):
    summary_path = output / "summary.json"
    if summary_path.is_file():
        return json.loads(summary_path.read_text())
    curve = {}
    highest = None
    for index, row in enumerate(rows, 1):
        if row["reward"] is not None:
            highest = row["reward"] if highest is None else max(highest, row["reward"])
        if index % 3 == 0:
            curve[str(index)] = measurement.direction * highest if highest is not None else None
    audit = measurement.judge(best["source"]) if best is not None else None
    summary = {
        "task": task_id,
        "method": method,
        "solves_used": len(rows),
        "solver_attempts": sum(row.get("attempts_used", 1) for row in rows),
        "metric": measurement.metric,
        "best": best,
        "curve": curve,
        "final_rejudge": audit,
    }
    write_json(summary_path, summary)
    return summary


def run_fixed_pi(
    *,
    task_id,
    repository,
    output,
    solver,
    api_key,
    retry_solver_output=False,
    max_output_retries=DEFAULT_MAX_OUTPUT_RETRIES,
    apollo_pi=None,
):
    """Run or resume one fixed control with its original, protected verifier."""
    measurement = SkyDiscoverMeasurement(
        task_id=task_id,
        repository=repository,
        solver=solver,
        api_key=api_key,
        retry_solver_output=retry_solver_output,
        max_output_retries=max_output_retries,
        apollo_pi=apollo_pi,
    )
    with run_owner(output) as output:
        rows, best = measurement.measure(output, slots=18)
        return summarize(
            output,
            task_id=task_id,
            method="fixed_apollo_pi" if apollo_pi is not None else "fixed_pi",
            measurement=measurement,
            rows=rows,
            best=best,
        )

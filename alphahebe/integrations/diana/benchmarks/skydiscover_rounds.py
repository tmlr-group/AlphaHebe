"""Checkpointed, sequential solver rounds for the matched SkyDiscover protocol."""

from __future__ import annotations

import fcntl
import json
import math
import re
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.native import native_harness
from alphahebe.integrations.diana.provenance import implementation_identity, verify_runtime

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


def _rounds(root, binding, seed, slots, solve, judge):
    """Resume judged rounds or an exact saved submission without re-dispatching Pi."""
    identity = {"binding": binding, "seed_sha256": _sha(seed), "solver_rounds": slots}
    manifest = root / "measurement.json"
    if manifest.exists():
        if digest(json.loads(manifest.read_text())) != digest(identity):
            raise ValueError("Saved SkyDiscover measurement has a different binding")
    else:
        write_json(manifest, identity)
    rows = []
    incumbent = None
    for number in range(1, slots + 1):
        folder = root / f"solve-{number:02d}"
        dispatch = folder / "dispatch.json"
        generation = folder / "generation.json"
        verdict = folder / "verdict.json"
        source = incumbent["source"] if incumbent is not None else seed
        previous = incumbent["verdict"] if incumbent is not None else (rows[-1] if rows else None)
        previous = previous.get("feedback") if previous is not None else None
        planned = {"round": number, "input_sha256": _sha(source), "feedback": previous}
        if dispatch.exists():
            saved = json.loads(dispatch.read_text())
            if any(saved[key] != value for key, value in planned.items()):
                raise ValueError("Saved SkyDiscover continuation does not match the incumbent")
        else:
            if generation.exists() or verdict.exists():
                raise ValueError("Saved SkyDiscover outcome has no dispatch")
            execution_id = uuid4().hex
            folder.mkdir(mode=0o700, exist_ok=True)
            write_json(dispatch, planned | {"execution_id": execution_id})
            write_json(generation, solve(source, previous, execution_id))
        submission = json.loads(generation.read_text())["source"] if generation.exists() else None
        if verdict.exists():
            result = json.loads(verdict.read_text())
        else:
            if generation.exists():
                result = (
                    judge(submission)
                    if submission
                    else {
                        "reward": None,
                        "feedback": {"outcome": "no_submission"},
                    }
                )
            else:
                # After an ambiguous interruption the provider may already have run.
                # Charge the slot and proceed, so recovery never increases the budget.
                result = {"reward": None, "feedback": {"outcome": "interrupted_dispatch"}}
            write_json(
                verdict, result | {"source_sha256": _sha(submission) if submission else None}
            )
            result = json.loads(verdict.read_text())
        if result["source_sha256"] != (_sha(submission) if submission else None) or (
            result["reward"] is not None and not submission
        ):
            raise ValueError("Saved source differs from the SkyDiscover judge receipt")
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


def _solve(agent, public_task, problem, source, feedback, execution_id):
    prompt = f"{problem}\n\n```python\n{source}\n```"
    if feedback is not None:
        prompt += f"\n\nPrevious verifier feedback:\n{json.dumps(feedback, sort_keys=True)}"
    task = replace(public_task, problem=prompt, metadata={"execution_id": execution_id})
    response = agent.solve(task)
    budget = response.response_json.get("tool_budget")
    if not isinstance(budget, dict) or budget.get("max_tool_calls") != 16:
        raise RuntimeError("Pi did not return the trusted 16-tool budget receipt")
    text = response.raw_output or response.answer or ""
    match = SUBMISSION.search(text)
    return {
        "source": (match[1].strip() or None) if match else None,
        "response": asdict(response),
        "problem": prompt,
    }


class SkyDiscoverMeasurement:
    """One bound benchmark, common seed, and isolated native Pi configuration."""

    def __init__(self, *, task_id, repository, solver, api_key):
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
            "implementation": implementation_identity(),
        }
        self.scorer = EvoXProblemsScorer()
        self.scorer.setup({})

    def judge(self, source):
        return _judge(self.task, self.scorer, self.metric, self.direction, source)

    def measure(self, root, *, slots, prompt=None, extension=None):
        from alphadiana.harness.pi.agent import PiAgent

        harness = {"prompt": prompt, "extension": extension}
        with _extension_binding(extension) as mount:
            material = self.solver | mount
            if prompt is not None:
                material["system_prompt"] = prompt
            agent = PiAgent()
            agent.setup(material | {"api_key": self.api_key})
            try:
                return _rounds(
                    root,
                    self.binding | {"harness": harness},
                    self.seed,
                    slots,
                    lambda source, feedback, execution_id: _solve(
                        agent, self.public_task, self.problem, source, feedback, execution_id
                    ),
                    self.judge,
                )
            finally:
                agent.teardown()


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
        "metric": measurement.metric,
        "best": best,
        "curve": curve,
        "final_rejudge": audit,
    }
    write_json(summary_path, summary)
    return summary


def run_fixed_pi(*, task_id, repository, output, solver, api_key):
    """Run or resume one Fixed Pi control with its original, protected verifier."""
    measurement = SkyDiscoverMeasurement(
        task_id=task_id, repository=repository, solver=solver, api_key=api_key
    )
    with run_owner(output) as output:
        rows, best = measurement.measure(output, slots=18)
        return summarize(
            output,
            task_id=task_id,
            method="fixed_pi",
            measurement=measurement,
            rows=rows,
            best=best,
        )

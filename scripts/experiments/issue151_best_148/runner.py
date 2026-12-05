"""Run one fresh #151 best-continuation cell in its frozen historical runtime.

The historical wheel owns methods and Diana adapters. This experiment driver
owns the new, isolated continuation/retry receipts and the 148-cell manifest.
It never changes installed packages or previous experiments.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import logging
import os
import runpy
import time
import traceback
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4


def read(path):
    return json.loads(Path(path).read_text())


def json_identity(value):
    def encode(item):
        if isinstance(item, bytes):
            return {"bytes_sha256": hashlib.sha256(item).hexdigest(), "bytes_length": len(item)}
        raise TypeError(f"Unsupported experiment identity value: {type(item).__name__}")

    return json.loads(json.dumps(value, default=encode, allow_nan=False))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(json_identity(value), sort_keys=True, allow_nan=False))
    temporary.chmod(0o600)
    temporary.replace(path)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def bind(path, value):
    value = json_identity(value)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen experiment binding differs: {path}")
    else:
        save(path, value)


def best_of(entries):
    return max(
        (row for row in entries if row is not None and row["verdict"]["reward"] is not None),
        key=lambda row: row["verdict"]["reward"],
        default=None,
    )


def block_start(root, policy, original):
    """Freeze the start before dispatch; future blocks cannot leak into replay."""
    path = root / "start.json"
    if path.exists():
        state = read(path)
        if state["policy"] != policy or state["original_sha256"] != sha(original):
            raise ValueError("Block start policy or original program changed")
        return state["incumbent"]
    prior = []
    if policy == "best" and root.name.startswith("measurement-"):
        index = int(root.name.split("-")[-1])
        for number in range(index):
            public = root.parent / f"measurement-{number:02d}" / "public.json"
            if not public.is_file():
                raise ValueError("Cannot start a block before its predecessors finish")
            prior.append(read(public)["best"])
    incumbent = best_of(prior)
    save(path, {"policy": policy, "original_sha256": sha(original), "incumbent": incumbent})
    return incumbent


def rounds(root, *, binding, original, slots, solve, judge, policy="best", retries=10):
    """Count logical opportunities separately from their retained attempts."""
    bind(root / "measurement.json", {"binding": binding, "slots": slots, "policy": policy})
    incumbent = block_start(root, policy, original)
    fresh_best = None
    rows = []
    for number in range(1, slots + 1):
        folder = root / f"solve-{number:02d}"
        source = incumbent["source"] if incumbent else original
        feedback = (
            incumbent["verdict"]["feedback"]
            if incumbent
            else rows[-1]["feedback"]
            if rows
            else None
        )
        planned = {"round": number, "input_sha256": sha(source), "feedback": feedback}
        bind(folder / "input.json", planned)
        result_path = folder / "verdict.json"
        if result_path.exists():
            result = read(result_path)
            attempt = folder / f"attempt-{result['attempts_used']:04d}"
            submission = read(attempt / "generation.json").get("source")
        else:
            retry_feedback = feedback
            for attempt_number in range(1, retries + 2):
                attempt = folder / f"attempt-{attempt_number:04d}"
                dispatch = attempt / "dispatch.json"
                generation = attempt / "generation.json"
                verdict = attempt / "verdict.json"
                if not dispatch.exists():
                    save(dispatch, planned | {"execution_id": uuid4().hex, "at": time.time()})
                    try:
                        output = solve(source, retry_feedback, read(dispatch)["execution_id"])
                    except Exception as exc:
                        save(
                            attempt / "error.json",
                            {"error": str(exc), "traceback": traceback.format_exc()},
                        )
                        output = {"source": None, "response": {}, "error": type(exc).__name__}
                    save(generation, output)
                elif not generation.exists():
                    from alphahebe.integrations.diana.native import native_harness

                    native_harness().cleanup_podman_execution(read(dispatch)["execution_id"])
                    # A lost response can have consumed budget. Preserve it and
                    # advance to a distinct attempt, never replay the same call.
                    save(
                        generation,
                        {"source": None, "response": {}, "error": "interrupted_dispatch"},
                    )
                submission = read(generation).get("source")
                if not verdict.exists():
                    judged = (
                        judge(submission)
                        if submission
                        else {"reward": None, "feedback": {"outcome": "no_submission"}}
                    )
                    save(
                        verdict, judged | {"source_sha256": sha(submission) if submission else None}
                    )
                result = read(verdict)
                if result["source_sha256"] != (sha(submission) if submission else None):
                    raise ValueError("Saved submission differs from its judge receipt")
                if result["reward"] is not None:
                    break
                retry_feedback = result["feedback"] | {"next_attempt": attempt_number + 1}
            result = result | {"attempts_used": attempt_number}
            if result["reward"] is None:
                result["feedback"] = result["feedback"] | {"retry_exhausted": True}
            save(result_path, result)
        rows.append(result)
        if result["reward"] is not None:
            fresh = {"source": submission, "round": number, "verdict": result}
            fresh_best = best_of([fresh_best, fresh])
            incumbent = best_of([incumbent, fresh])
    return rows, fresh_best


def printed_output_rejection(messages):
    """Keep the official strict JSON contract; never accept an extracted score."""
    for message in messages:
        if not message.startswith("Failed to parse evaluator JSON:") or "\nOutput: " not in message:
            continue
        try:
            stdout = ast.literal_eval(message.split("\nOutput: ", 1)[1])
            if not isinstance(stdout, str):
                continue
            lines = stdout.strip().splitlines()
            footer = json.loads(lines[-1])
        except (SyntaxError, ValueError, TypeError, IndexError):
            continue
        if (
            len(lines) > 1
            and isinstance(footer, dict)
            and footer.get("status") == "success"
            and isinstance(footer.get("metrics"), dict)
            and "combined_score" in footer
        ):
            error = (
                "Extra program output violated the evaluator's strict JSON contract; remove prints"
            )
            return {
                "reward": None,
                "feedback": {"outcome": "invalid", "raw_metric": None, "candidate_error": error},
                "judge": {"failure_stage": "candidate_stdout", "stdout_sha256": sha(stdout)},
            }
    return None


@contextmanager
def math_capacity():
    # Queue before the historical adapter's 30-second OCI startup timer.
    location = os.environ.get("HEBE148_RUNTIME_ROOT")
    if location is None:
        yield
        return
    root = Path(location)
    admission = runpy.run_path(str(root / "container_admission.py"))
    with judge_slot(root / "math-judge-slots"):
        maximum = int(Path("/proc/sys/kernel/keys/maxkeys").read_text())
        while admission["used_keys"](os.getuid()) >= max(1, maximum - 40):
            time.sleep(1)
        previous = os.environ.get("HEBE148_JUDGE_ADMITTED")
        os.environ["HEBE148_JUDGE_ADMITTED"] = "1"
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop("HEBE148_JUDGE_ADMITTED", None)
            else:
                os.environ["HEBE148_JUDGE_ADMITTED"] = previous


class MathMeasurement:
    def __init__(self, row, settings, key):
        from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import (
            SkyDiscoverMeasurement,
        )

        self.native = SkyDiscoverMeasurement(
            task_id=row["task"],
            repository=settings["skydiscover_root"],
            solver=settings["solver"],
            api_key=key,
            retry_solver_output=True,
            max_output_retries=10,
            apollo_pi=settings.get("apollo_pi"),
        )
        self.task = self.native.task
        self.binding = self.native.binding
        self.settings = settings
        self.metric, self.direction = self.native.metric, self.native.direction

    def judge(self, source):
        messages = []

        class Capture(logging.Handler):
            def emit(self, record):
                messages.append(record.getMessage())

        logger = logging.getLogger("skydiscover.evaluation.container_evaluator")
        capture = Capture(level=logging.ERROR)
        logger.addHandler(capture)
        try:
            with math_capacity():
                return self.native.judge(source)
        except Exception as exc:
            rejected = printed_output_rejection(messages)
            if (
                type(exc).__name__ != "EvoXEvaluationError"
                or getattr(exc, "stage", None) != "result"
                or rejected is None
            ):
                raise
            return rejected
        finally:
            logger.removeHandler(capture)

    def measure(self, root, *, slots, prompt=None, extension=None):
        from alphadiana.harness.pi.agent import PiAgent

        from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import (
            _extension_binding,
            _solve,
        )

        native = self.native
        with ExitStack() as stack:
            material = native.solver | stack.enter_context(_extension_binding(extension))
            if prompt is not None:
                material["system_prompt"] = prompt
            material["api_key"] = native.api_key
            if native.apollo_tools:
                workspace = stack.enter_context(TemporaryDirectory(prefix="hebe148-math-mcp-"))
                material["tool_session"] = native.apollo_tools.session(workspace)

            def solve(source, feedback, execution_id):
                agent = PiAgent()
                agent.setup(material | {"_execution_id": execution_id})
                try:
                    return _solve(
                        agent,
                        native.public_task,
                        native.problem,
                        source,
                        feedback,
                        execution_id,
                        retry_solver_output=True,
                        apollo_tools=native.apollo_tools,
                    )
                finally:
                    agent.teardown()

            return rounds(
                root,
                binding=self.binding | {"prompt": prompt, "extension": extension},
                original=native.seed,
                slots=slots,
                solve=solve,
                judge=self.judge,
                policy=self.settings["solution_start"],
                retries=10,
            )


@contextmanager
def judge_slot(root):
    """Bound official ALE CPU judging while all 148 solver lanes stay concurrent."""
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for number in range(2):
            with (root / f"{number}.lock").open("a") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(stream, fcntl.LOCK_UN)
                return
        time.sleep(2)


class ALEMeasurement:
    def __init__(self, row, settings, key):
        from alphadiana.benchmarks.ale_bench import ALEBenchBenchmark, ALEBenchScorer

        from alphahebe.integrations.diana.provenance import verify_runtime

        self.settings, self.key = settings, key
        benchmark = ALEBenchBenchmark()
        (self.task,) = benchmark.load_tasks(
            settings["ale_benchmark"] | {"problem_ids": [row["task"]]}
        )
        self.public_task = benchmark.public_task(self.task)
        if self.task.metadata["public_seed_count"] != 50:
            raise ValueError("ALE requires the full 50 public cases")
        self.metric = "absolute_score"
        self.direction = 1 if self.task.metadata["score_type"] == "maximize" else -1
        self.public = ALEBenchScorer()
        self.public.setup(settings["ale_scorer"] | {"evaluation_mode": "public"})
        self.private = ALEBenchScorer()
        self.private.setup(settings["ale_scorer"] | {"evaluation_mode": "private"})
        self.binding = {
            "task": asdict(self.task),
            "solver": settings["solver"],
            "runtime": verify_runtime(),
            "benchmark": settings["ale_benchmark"],
            "scorer": settings["ale_scorer"],
        }
        self.apollo = None
        if settings.get("apollo_pi"):
            from alphahebe.integrations.apollo.skydiscover import ApolloPiTools

            self.apollo = ApolloPiTools(settings["apollo_pi"])
            self.binding["apollo"] = self.apollo.identity | {"max_calls": 32}

    def judge(self, source, *, private=False):
        with judge_slot(Path(self.settings["judge_slots"])):
            # Each official worker owns a submission and a tool container. Keep
            # room for both judge slots before entering their resource timers.
            admission = runpy.run_path(str(Path(__file__).with_name("container_admission.py")))
            maximum = int(Path("/proc/sys/kernel/keys/maxkeys").read_text())
            reserve = max(40, 4 * self.settings["ale_scorer"]["num_workers"] + 8)
            while admission["used_keys"](os.getuid()) >= max(1, maximum - reserve):
                time.sleep(1)
            result = (self.private if private else self.public).score_source(self.task, source)
        evidence = result.metadata
        mode = "private" if private else "public"
        if evidence.get("evaluation_mode") != mode or evidence.get("source_sha256") != sha(source):
            raise ValueError("Official ALE source or split receipt differs")
        if not private and (
            evidence.get("public_seed_count") != 50 or len(evidence.get("case_results", [])) != 50
        ):
            raise ValueError("Official ALE public coverage differs")
        valid = evidence.get("judge_result") == "ACCEPTED"
        if evidence.get("judge_result") == "INTERNAL_ERROR":
            raise RuntimeError("Official ALE infrastructure failure")
        raw = evidence.get("absolute_score")
        return {
            "reward": self.direction * raw if valid else None,
            "feedback": {
                "outcome": "valid" if valid else "invalid",
                "raw_metric": raw,
                "metrics": {"combined_score": self.direction * raw if valid else None},
                "judge_result": evidence.get("judge_result"),
                "official": evidence,
            },
            "judge": evidence,
        }

    def measure(self, root, *, slots, prompt=None, extension=None):
        from alphadiana.harness.pi.agent import PiAgent

        from alphahebe.integrations.diana.benchmarks.skydiscover_rounds import _extension_binding

        with ExitStack() as stack:
            material = self.settings["solver"] | stack.enter_context(_extension_binding(extension))
            if prompt is not None:
                material["system_prompt"] = prompt
            material["api_key"] = self.key

            def solve(source, feedback, execution_id):
                with TemporaryDirectory(prefix="hebe148-ale-work-") as directory:
                    workspace = Path(directory)
                    if source:
                        (workspace / "solution.cpp").write_text(source)
                    config = material | {"_execution_id": execution_id}
                    metadata = dict(self.public_task.metadata)
                    if self.apollo:
                        session = self.apollo.session(directory)
                        session["max_calls"] = 32
                        args = session["server"]["args"]
                        args[args.index("--max-tool-calls") + 1] = "32"
                        config["tool_session"] = session
                        metadata["mcp_tool_grants"] = list(session["tool_ids"])
                    statement = self.public_task.problem
                    statement += (
                        "\n\nWrite your complete C++20 submission to solution.cpp. "
                        "Inspect and improve the supplied prior program."
                    )
                    if source:
                        statement += f"\n\nPrior program:\n```cpp\n{source}\n```"
                    if feedback:
                        statement += "\n\nPublic verifier feedback:\n" + json.dumps(feedback)
                    task = replace(self.public_task, problem=statement, metadata=metadata)
                    agent = PiAgent()
                    agent.setup(config)
                    try:
                        response = (
                            agent.solve(task)
                            if self.apollo
                            else agent._solve(task, retained_workspace=workspace)
                        )
                    finally:
                        agent.teardown()
                    budget = response.response_json.get("tool_budget", {})
                    if budget.get("max_tool_calls") != 32:
                        raise ValueError("ALE Pi did not return the 32-tool budget receipt")
                    if self.apollo:
                        receipt = response.metadata.get("mcp_tool_session", {})
                        if (
                            receipt.get("status") != "closed"
                            or receipt.get("max_calls") != 32
                            or receipt.get("client_ready") is not True
                        ):
                            raise ValueError("Apollo ALE tool-session receipt differs")
                        if not 0 <= receipt["actual_calls"] <= 32:
                            raise ValueError("Apollo ALE exceeded tool budget")
                    path = workspace / "solution.cpp"
                    submission = None
                    if (
                        path.is_file()
                        and not path.is_symlink()
                        and path.stat().st_size <= 512 * 1024
                    ):
                        submission = path.read_text() or None
                    return {
                        "source": submission,
                        "response": asdict(response),
                        "problem": statement,
                    }

            return rounds(
                root,
                binding=self.binding | {"prompt": prompt, "extension": extension},
                original="",
                slots=slots,
                solve=solve,
                judge=self.judge,
                policy=self.settings["solution_start"],
                retries=10,
            )


class Measurements:
    def __init__(self, root, measurement, method, identity, outer_steps):
        self.root, self.measurement, self.method = root, measurement, method
        self.identity, self.outer_steps = json_identity(identity), outer_steps
        self.cache, self.artifacts = {}, {}
        path = root / "measurements.json"
        if not path.exists():
            save(path, {"identity": identity, "entries": []})
        self.state = read(path)
        if self.state["identity"] != self.identity:
            raise ValueError("Cell identity changed")

    def read(self, artifact):
        from alphahebe._internal.json_file import digest
        from alphahebe.integrations.diana.benchmarks.skydiscover_matched import _artifact_bindings

        key = digest(artifact)
        entries = self.state["entries"]
        if key not in entries:
            if len(entries) >= 1 + self.outer_steps:
                raise ValueError("Harness block capacity exceeded")
            entries.append(key)
            save(self.root / "measurements.json", self.state)
        self.artifacts[key] = artifact
        if key not in self.cache:
            root = self.root / f"measurement-{entries.index(key):02d}"
            public = root / "public.json"
            if public.exists():
                self.cache[key] = read(public)
            else:
                rows, best = self.measurement.measure(
                    root, slots=3, **_artifact_bindings(self.method, artifact)
                )
                traces = []
                for index, row in enumerate(rows, 1):
                    attempt = root / f"solve-{index:02d}" / f"attempt-{row['attempts_used']:04d}"
                    generation = read(attempt / "generation.json")
                    response = generation.get("response", {})
                    traces.append(
                        {
                            "round": index,
                            "source": generation.get("source"),
                            "problem": generation.get("problem"),
                            "verdict": row["feedback"],
                            "finish_reason": response.get("finish_reason"),
                            "token_usage": response.get("token_usage", {}),
                            "trajectory": response.get("trajectory", []),
                            "tool_budget": response.get("response_json", {}).get("tool_budget"),
                            "wall_time_sec": response.get("wall_time_sec", 0),
                        }
                    )
                self.cache[key] = {"key": key, "rows": rows, "best": best, "traces": traces}
                save(public, self.cache[key])
        return self.cache[key]

    def seen(self, artifact):
        from alphahebe._internal.json_file import digest

        return digest(artifact) in self.cache

    def finished(self):
        return [self.cache[key] for key in self.state["entries"]]


def run_cell(row, settings, key, output):
    from alphahebe.integrations.diana.benchmarks.skydiscover_methods import run_method
    from alphahebe.integrations.openai import OpenAIMessageLLM

    measurement = (MathMeasurement if row["suite"] == "math" else ALEMeasurement)(
        row, settings, key
    )
    identity = json_identity({"row": row, "settings": settings, "measurement": measurement.binding})
    bind(output / "binding.json", identity)
    if (output / "summary.json").exists():
        return read(output / "summary.json")
    method = row["method"]
    if method == "fixed_pi":
        rows, best = measurement.measure(output, slots=18)
    else:
        outer_steps = 5 if row["suite"] == "math" else 9
        measurements = Measurements(output, measurement, method, identity, outer_steps)
        model = OpenAIMessageLLM(**(settings["reflection"] | {"allow_missing_output": True}))
        functions = runpy.run_path(str(Path(__file__).with_name("search.py")))
        start = settings["solver"]["system_prompt"]
        if method == "gepa":
            details = functions["_gepa"](
                start,
                measurements,
                model,
                settings["seed"],
                output,
                retry_proposer_output=True,
                max_output_retries=10,
            )
        elif method == "meta_harness":
            details = functions["_meta"](
                "export default function (_pi: unknown) {}\n",
                measurements,
                settings["meta_harness"],
                output,
                retry_proposer_output=True,
                max_output_retries=10,
            )
        else:
            details = run_method(method, start, measurements, model, settings, output)
        save(output / "method.json", dict(details))
        blocks = measurements.finished()
        rows = [r for b in blocks for r in b["rows"]]
        best = best_of([b["best"] for b in blocks])
    if row["suite"] == "ale" and best:
        final = measurement.judge(best["source"], private=True)
        save(output / "private" / "final.json", final)
    else:
        final = measurement.judge(best["source"]) if best else None
    result = {
        "status": "complete"
        if best and final and final["reward"] is not None
        else "finished_unscored",
        "cell": row,
        "solves_used": len(rows),
        "valid_solves": sum(r["reward"] is not None for r in rows),
        "solver_attempts": sum(r["attempts_used"] for r in rows),
        "best": best,
        "metric": measurement.metric,
        "direction": measurement.direction,
        "final_rejudge": final,
        "completed_at": time.time(),
    }
    save(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=Path, required=True)
    args = parser.parse_args()
    cell = read(args.cell)
    output = Path(cell["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        credentials = read(cell["credential_file"])
        os.environ.update(credentials)
        run_cell(
            cell["row"],
            read(cell["settings_file"]),
            credentials["SKYDISCOVER_SOLVER_API_KEY"],
            output,
        )


if __name__ == "__main__":
    main()

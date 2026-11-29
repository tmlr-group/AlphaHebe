"""Private supervisor/guardian for one already-reserved numeric pipeline job.

The guardian remains a live group leader after the pipeline returns, so Core can
stop the owned group before reaping it. Both guardian and pipeline watch their
owner pipe: losing an owner kills their own group, never a persisted/reused PID.
This is an execution boundary for the declared numeric profile, not a sandbox.
"""

from __future__ import annotations

import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

from alphacore.execution.process_group import stop_process_group
from alphacore.storage import FileLease, read_bytes

from alphahebe._internal.bindings import factory_identity, resolve_callable
from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts.configuration import ConfigurationCodec
from alphahebe.runs import RunRepository
from alphahebe.runs.jobs import TERMINAL_JOB_STATES
from alphahebe.runs.provenance import implementation_identity
from alphahebe.workflows.fixed.config import parse_pipeline_config


def _load(repository, job_id, dispatch_id):
    job = repository.get_job(job_id)
    if job.dispatch_id != dispatch_id or job.state in TERMINAL_JOB_STATES:
        raise ValueError("numeric worker does not own this active reservation")
    if job.implementation != implementation_identity():
        raise ValueError("numeric worker implementation identity changed")
    inputs = json.loads(json.dumps(asdict(job)["inputs"]))
    if inputs["schema"] != "alphahebe.numeric-job.v1":
        raise ValueError("unsupported numeric job schema")
    stored = inputs["configuration"]
    config = parse_pipeline_config(stored["configuration"], base_dir=stored["base_dir"])
    if config.identity != stored or config.run["resume"]:
        raise ValueError("numeric worker configuration changed or requests continuation")
    factory = inputs["session_factory"]
    if factory is not None and factory_identity(factory["reference"]) != factory:
        raise ValueError("bound optimizer fixture source changed")
    return job, inputs, config


def _watch_owner():
    def watch():
        try:
            os.read(0, 1)
        finally:
            # We are still a member of this owned group. The group identity is
            # obtained from ourselves, not from a saved process receipt.
            os.killpg(os.getpgrp(), signal.SIGKILL)

    threading.Thread(target=watch, daemon=True).start()


def _command(mode, repository, job_id, dispatch_id):
    return [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "alphahebe.workflows.numeric._internal.job_worker",
        mode,
        str(repository.root),
        job_id,
        dispatch_id,
    ]


def _execute(repository, job_id, dispatch_id):
    _watch_owner()
    job, inputs, config = _load(repository, job_id, dispatch_id)
    from alphahebe.workflows.fixed.runtime import run_pipeline
    from alphahebe.workflows.numeric._internal.publication import publish_and_measure

    factory = inputs["session_factory"]
    session = resolve_callable(factory["reference"])() if factory else None
    run_pipeline(config, session=session)
    publish_and_measure(repository, job, config)


def _guardian(repository, job_id, dispatch_id):
    _watch_owner()
    _, inputs, _ = _load(repository, job_id, dispatch_id)
    directory = Path(inputs["directory"])
    with (directory / "pipeline.log").open("xb") as log:
        child = subprocess.Popen(
            _command("execute", repository, job_id, dispatch_id),
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=log,
        )
        # Keep stdin open even after execution exits. A sudden guardian death
        # closes it; a still-running pipeline then stops its own group.
        try:
            code = child.wait()
            sys.stdout.write(json.dumps({"exit_code": code}) + "\n")
            sys.stdout.flush()
            threading.Event().wait()
        finally:
            child.stdin.close()


def _receipt(output: Path, config, elapsed, job):
    names = [
        "private/phase.json",
        "private/configuration.json",
        "private/task-identity.json",
        "private/search.json",
        "private/search-result.json",
        "private/acceptance.json",
        "selected.json",
        "result.json",
    ]
    names.extend(
        path.relative_to(output).as_posix()
        for path in sorted((output / "private/executions/receipts").glob("*.json"))
    )
    if job.inputs["parent_version_id"] is not None:
        names.append("private/publication.json")
    contents = {name: read_bytes(output, name, limit=16 * 1024 * 1024) for name in names}
    if json.loads(contents["private/phase.json"]) != {"stage": "complete"}:
        raise ValueError("numeric pipeline has no complete phase receipt")
    if json.loads(contents["private/configuration.json"]) != config.identity:
        raise ValueError("numeric pipeline receipt configuration changed")
    result = json.loads(contents["result.json"])
    if (
        result["schema"] != "alphahebe.pipeline-result.v1"
        or result["run_id"] != config.run["id"]
        or result["candidate_kind"] != "configuration"
    ):
        raise ValueError("numeric pipeline result identity changed")
    exported = json.loads(contents["selected.json"])
    if set(exported) != {"agent.json"}:
        raise ValueError("numeric selected configuration export is incomplete")
    selected = json.loads(exported["agent.json"])
    payload = ConfigurationCodec().dump(selected)
    if hashlib.sha256(payload.content).hexdigest() != result["artifact_digest"]:
        raise ValueError("numeric selected configuration digest changed")
    search = json.loads(contents["private/search.json"])
    if digest(search["state"]) != search["digest"] or "terminal" not in search["state"]:
        raise ValueError("numeric search journal has no verified terminal receipt")
    if any(call["status"] != "complete" for call in search["state"]["calls"]):
        raise ValueError("numeric search retains an unresolved effect")
    acceptance = json.loads(contents["private/acceptance.json"])
    state = acceptance["state"]
    if (
        digest(state) != acceptance["digest"]
        or state["identity"] != search["state"]["identity"]
        or len(state["calls"]) != 1
        or state["calls"][0]["status"] != "complete"
        or state["calls"][0]["result"] != result["acceptance"]
    ):
        raise ValueError("numeric independent repeat receipt is missing or changed")
    receipt = {
        "schema": "alphahebe.numeric-job-receipt.v1",
        "started": True,
        "result": result,
        "result_digest": digest(result),
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
        "wall_seconds": elapsed,
        "cleanup_scope": "owned numeric pipeline and Pi process group only",
    }
    if job.inputs["parent_version_id"] is not None:
        journal = json.loads(contents["private/publication.json"])
        state = journal["state"]
        if (
            digest(state) != journal["digest"]
            or state["identity"]
            != {
                "schema": "alphahebe.numeric-publication.v1",
                "job_id": job.job_id,
                "dispatch_id": job.dispatch_id,
                "run_id": job.run_id,
                "implementation": asdict(job)["implementation"],
            }
            or len(state["calls"]) != 3
            or any(call["status"] != "complete" for call in state["calls"])
            or "terminal" not in state
            or state["calls"][0]["request"]
            != {
                "operation": "publish",
                "parent_version_id": job.inputs["parent_version_id"],
                "selected_digest": result["artifact_digest"],
            }
        ):
            raise ValueError("numeric publication has no bound completed measurement")
        terminal = state["terminal"]
        if state["calls"][0]["result"] != {
            "version_id": terminal["selected"]["version_id"],
            "artifact_digest": result["artifact_digest"],
        }:
            raise ValueError("numeric publication selected version changed")
        for index, role in enumerate(("parent", "selected"), 1):
            row, call = terminal[role], state["calls"][index]
            if call != {
                "request": {
                    "operation": "measure",
                    "role": role,
                    "version_id": row["version_id"],
                    "artifact_digest": row["artifact_digest"],
                },
                "status": "complete",
                "result": row["result"],
            }:
                raise ValueError("numeric publication measurement differs from its journal")
        if terminal["parent"]["version_id"] != job.inputs["parent_version_id"]:
            raise ValueError("numeric publication measured another parent")
        receipt["publication"] = state["terminal"]
        search_result = json.loads(contents["private/search-result.json"])
        measurements = 0
        for name, raw in contents.items():
            if name.startswith("private/executions/receipts/"):
                measurement = json.loads(raw)
                calls = measurement["state"]["calls"]
                if (
                    digest(measurement["state"]) != measurement["digest"]
                    or len(calls) != 1
                    or calls[0]["status"] != "complete"
                ):
                    raise ValueError("numeric execution receipt is incomplete")
                measurements += len(calls[0]["result"]["outcomes"])
        # A bounded-chat context rollover continues the same controller
        # invocation and its persisted budgets; it is not another optimizer call.
        # Retries remain forbidden, including when rollover is enabled.
        sessions = search_result["sessions"]
        restarts = search_result.get("session_restarts", {})
        if (
            not isinstance(sessions, list)
            or not sessions
            or (len(sessions) != 1 and not config.search["controller_session_rollover"])
            or restarts != {"count": 0, "scope": "current_controller_invocation"}
            or type(restarts.get("count")) is not int
            or measurements > 6
        ):
            raise ValueError("numeric execution exceeded the admitted profile")
        receipt["usage"] = {
            "improver_calls": 1,
            "optimizer_calls": 1,
            "target_measurements": measurements + 3,
            "training_steps": 0,
            "diagnostics": 0,
            "wall_seconds": elapsed,
        }
    return receipt


def _supervise(repository, job_id, dispatch_id):
    job = repository.get_job(job_id)
    directory = Path(job.inputs["directory"])
    with FileLease.acquire(directory / "owner.lock"):
        child = None
        cleanup_confirmed = False
        started = time.monotonic()
        failure = None
        terminal = None
        try:
            job, inputs, config = _load(repository, job_id, dispatch_id)
            write_json(directory / "owner.json", {"dispatch_id": dispatch_id})
            if job.cancel_requested:
                terminal = "cancelled"
            else:
                child = subprocess.Popen(
                    _command("guardian", repository, job_id, dispatch_id),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=sys.stderr,
                    start_new_session=True,
                )
                deadline = started + inputs["timeout_seconds"]
                while terminal is None:
                    if repository.get_job(job_id).cancel_requested:
                        terminal = "cancelled"
                        break
                    if time.monotonic() >= deadline:
                        terminal = "failed"
                        failure = "Numeric job exceeded its original wall-time budget"
                        break
                    ready, _, _ = select.select([child.stdout], [], [], 0.02)
                    if ready:
                        line = child.stdout.readline(4097)
                        if not line or len(line) > 4096:
                            raise RuntimeError("Numeric guardian exited without an owned result")
                        message = json.loads(line)
                        if set(message) != {"exit_code"} or type(message["exit_code"]) is not int:
                            raise ValueError("Invalid numeric guardian result")
                        terminal = "succeeded" if message["exit_code"] == 0 else "failed"
                        if terminal == "failed":
                            failure = "Numeric pipeline failed; inspect its original private log"
        finally:
            if child is not None:
                try:
                    # The guardian waits for cleanup even after the pipeline
                    # returns, preserving a live unreaped group leader here.
                    if os.getpgid(child.pid) != child.pid:
                        raise RuntimeError("Numeric guardian group ownership was lost")
                    stop_process_group(child)
                    child.wait(timeout=5)
                    cleanup_confirmed = True
                finally:
                    child.stdin.close()
                    child.stdout.close()
            else:
                cleanup_confirmed = True
        elapsed = time.monotonic() - started
        receipt = {
            "schema": "alphahebe.numeric-job-receipt.v1",
            "started": child is not None,
            "wall_seconds": elapsed,
            "cleanup_scope": "owned numeric pipeline and Pi process group only",
        }
        if terminal == "succeeded":
            receipt = _receipt(Path(config.run["output"]), config, elapsed, job)
        repository.finish_job(
            job_id,
            dispatch_id=dispatch_id,
            state=terminal,
            receipt=receipt,
            cleanup_confirmed=cleanup_confirmed,
            error=failure,
        )


def main():
    mode, root, job_id, dispatch_id = sys.argv[1:]
    repository = RunRepository(root)
    if mode == "execute":
        _execute(repository, job_id, dispatch_id)
    elif mode == "guardian":
        _guardian(repository, job_id, dispatch_id)
    elif mode == "supervise":
        try:
            _supervise(repository, job_id, dispatch_id)
        except BaseException as exc:
            try:
                repository.record_job_uncertain(
                    job_id,
                    dispatch_id=dispatch_id,
                    error=(
                        "Numeric execution has no confirmed terminal receipt; "
                        "reconciliation required"
                    ),
                )
            except Exception as secondary:
                if hasattr(exc, "add_note"):
                    exc.add_note(f"Recording uncertainty also failed: {type(secondary).__name__}")
            raise
    else:
        raise ValueError("Unknown numeric worker operation")


if __name__ == "__main__":
    main()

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

from alphahebe._internal.json_file import digest
from alphahebe.artifacts.configuration import ConfigurationCodec
from alphahebe.pipeline.config import parse_pipeline_config
from alphahebe.pipeline.task import factory_identity, resolve_callable
from alphahebe.runs import RunRepository
from alphahebe.runs.jobs import TERMINAL_JOB_STATES
from alphahebe.runs.provenance import implementation_identity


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
        "alphahebe.workflows._internal.job_worker",
        mode,
        str(repository.root),
        job_id,
        dispatch_id,
    ]


def _execute(repository, job_id, dispatch_id):
    _watch_owner()
    _, inputs, config = _load(repository, job_id, dispatch_id)
    from alphahebe.pipeline.runtime import run_pipeline

    factory = inputs["session_factory"]
    session = resolve_callable(factory["reference"])() if factory else None
    run_pipeline(config, session=session)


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


def _receipt(output: Path, config, elapsed):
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
    return {
        "schema": "alphahebe.numeric-job-receipt.v1",
        "started": True,
        "result": result,
        "result_digest": digest(result),
        "files": {name: hashlib.sha256(content).hexdigest() for name, content in contents.items()},
        "wall_seconds": elapsed,
        "cleanup_scope": "owned numeric pipeline and Pi process group only",
    }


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
            receipt = _receipt(Path(config.run["output"]), config, elapsed)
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

"""Host-owned, bounded continuation through the ordinary task example."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from alphahebe._internal.json_file import write_json


def completed_work(output: Path) -> int:
    """Count retained completed solves, not PIDs or attempted restarts."""
    count = 0
    search = output / "native/private/search"
    for path in search.rglob("rounds.json"):
        count += sum(
            item.get("evidence", {}).get("status") == "complete"
            for item in json.loads(path.read_text())
        )
    for path in search.rglob("*.sample_0.json"):
        if "ale_feedback" in path.parts:
            count += json.loads(path.read_text()).get("completed_rounds", 0)
    return count


def diagnose_failure(output: Path, log: Path, started: float) -> dict:
    """Read the current nested exception; never classify a stale error as new."""
    paths = [log]
    nested = [
        p
        for p in (output / "native/private/search").rglob("worker.log")
        if p.stat().st_mtime >= started - 1
    ]
    paths.extend(sorted(nested, key=lambda p: p.stat().st_mtime)[-8:])
    text = "\n".join(
        line
        for path in paths
        for line in path.read_text(errors="replace")[-16000:].splitlines()
        if "predicted=" not in line
    )
    if re.search(r"AuthenticationError|invalid_api_key|HTTP[^\n]{0,60}\b(?:401|403)\b", text, re.I):
        kind, retry = "authentication", False
    elif re.search(
        r"identity[^\n]*(?:changed|differs)|non-code change|trust anchor|"
        r"unresolved; refusing|effects are unknown|already owned",
        text,
        re.I,
    ):
        kind, retry = "identity_or_unresolved_effect", False
    elif re.search(
        r"HTTP[^\n]{0,60}\b(?:429|500|502|503|504)\b|ReadTimeout|ConnectTimeout|"
        r"ConnectionReset|Connection refused|temporarily unavailable|timed out|"
        r"TimeoutExpired|tokenize|Native harness failed during "
        r"(?:protocol|context_exhausted)|public evaluation failed",
        text,
        re.I,
    ):
        kind, retry = "recoverable_runtime_failure", True
    else:
        kind, retry = "repair_required", False
    return {"kind": kind, "retry": retry, "evidence": [str(p) for p in paths]}


def supervise(config: dict) -> int:
    """Run under the original systemd task unit; retain all failed attempts."""
    required = {"task", "example", "output", "status", "logs"}
    if not required <= set(config) or set(config) - required - {
        "max_retries",
        "retry_delay_seconds",
    }:
        raise ValueError("Invalid recovery supervisor configuration")
    retries, delay = config.get("max_retries", 2), config.get("retry_delay_seconds", 30)
    if (
        type(retries) is not int
        or not 0 <= retries <= 10
        or type(delay) not in (int, float)
        or not 0 <= delay <= 300
    ):
        raise ValueError("Invalid bounded recovery retry policy")
    output, status_path = Path(config["output"]), Path(config["status"])
    example, logs = Path(config["example"]), Path(config["logs"])
    if not example.is_file() or not (output / "native/private/search-calls.json").is_file():
        raise ValueError("Recovery requires an existing example and experiment history")
    logs.mkdir(parents=True, exist_ok=True)
    previous = json.loads(status_path.read_text()) if status_path.exists() else {}
    epoch = f"{time.time_ns()}-{os.getpid()}"
    write_json(logs / (epoch + "-previous-status.json"), previous)
    base = previous.get("attempt", 0) + 1
    env = {**os.environ, "PYTHON": sys.executable, "OUTPUT": str(output)}
    consecutive = 0
    attempt = 0
    before = completed_work(output)

    def status(**fields):
        write_json(
            status_path,
            {
                "task": config["task"],
                "pid": os.getpid(),
                "time": time.time(),
                "attempt": base + attempt,
                "output": str(output),
                "recovery_epoch": epoch,
                **fields,
            },
        )

    while True:
        if (output / "experiment.json").is_file():
            status(state="completed", completed_solves=completed_work(output))
            return 0
        started = time.time()
        log = logs / f"{epoch}-attempt-{attempt}.log"
        with log.open("x") as stream:
            child = subprocess.Popen(
                ["bash", str(example), "run", "--recover"],
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            status(state="running", child_pid=child.pid, log=str(log), completed_before=before)
            code = child.wait()
        after = completed_work(output)
        if code == 0 and (output / "experiment.json").is_file():
            status(state="completed", log=str(log), completed_solves=after)
            return 0
        failure = diagnose_failure(output, log, started)
        event = {
            "task": config["task"],
            "attempt": base + attempt,
            "exit_code": code,
            "before": before,
            "after": after,
            "failure": failure,
            "log": str(log),
        }
        write_json(logs / f"{epoch}-attempt-{attempt}.json", event)
        consecutive = 0 if after > before else consecutive + 1
        if not failure["retry"] or consecutive > retries:
            status(
                state="failed_needs_inspection",
                log=str(log),
                exit_code=code,
                completed_solves=after,
                failure=failure,
                consecutive_failures=consecutive,
            )
            # This is a retained experiment fault, not a supervisor crash. The
            # established repair owner inspects it; systemd must not blindly loop.
            return 0
        status(
            state="retry_wait",
            log=str(log),
            retry_seconds=delay,
            completed_solves=after,
            failure=failure,
        )
        time.sleep(delay)
        before, attempt = after, attempt + 1

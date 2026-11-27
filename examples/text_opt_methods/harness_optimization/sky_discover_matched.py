"""Run, supervise, or inspect the 18 one-seed SkyDiscover experiments in #151."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted

if not __package__:
    # Preserve direct script invocation without shadowing an installed Hebe.
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from examples.text_opt_methods.harness_optimization.skydiscover.matched import (  # noqa: E402
    METHODS,
    run_cell,
)
from examples.text_opt_methods.harness_optimization.skydiscover.rounds import (  # noqa: E402
    METRICS,
    run_owner,
)

CHECK_SECONDS = 30 * 60
RETRY_SECONDS = (60, 180, 480)
CREDENTIAL = "SKYDISCOVER_SOLVER_API_KEY"
RETRY_FAILURE = "output-retry-exhausted.json"


def _read(path):
    return json.loads(path.read_text())


def _cells(root, methods):
    for task_id, method in product(METRICS, methods):
        yield task_id, method, root / task_id / method


def _state(root):
    owner = root / "owner.json"
    manifest = _read(owner)["manifest"] if owner.is_file() else {}
    cells = []
    for task, method, folder in _cells(root, manifest.get("methods", METHODS)):
        summary = folder / "summary.json"
        if summary.is_file():
            result = _read(summary)
            rejudge = result["final_rejudge"]
            valid = rejudge is not None and rejudge["reward"] is not None
            cells.append(
                {
                    "task": task,
                    "method": method,
                    "status": "complete" if valid else "unscored",
                    "solves": result["solves_used"],
                    "solver_attempts": result.get("solver_attempts", result["solves_used"]),
                    "best_raw": result["best"]["verdict"]["feedback"]["raw_metric"]
                    if result["best"] is not None
                    else None,
                    "summary": str(summary),
                }
            )
            continue
        attempts_file = folder / "attempts.json"
        state = _read(attempts_file) if attempts_file.is_file() else {}
        failure_file = folder / RETRY_FAILURE
        if failure_file.is_file():
            state.update(status="failed", output_retry_failure=_read(failure_file))
        cells.append(
            {
                "task": task,
                "method": method,
                "status": state.get("status", "pending"),
                "solves": sum(1 for _ in folder.glob("**/solve-*/verdict.json")),
                "attempt": state.get("attempt", 0),
                "last_exit": state.get("exit_code"),
                **(
                    {"output_retry_failure": state["output_retry_failure"]}
                    if "output_retry_failure" in state
                    else {}
                ),
            }
        )
    return {
        "observed_at": datetime.now(timezone.utc).isoformat(),
        "complete": sum(row["status"] == "complete" for row in cells),
        "unscored": sum(row["status"] == "unscored" for row in cells),
        "failed": sum(row["status"] == "failed" for row in cells),
        "cells": cells,
    }


def supervise(root, repository, config, *, max_active=None):
    """Keep one remote owner, with checkpoint-aware retries and periodic snapshots."""
    settings = _read(config)
    manifest = {"settings_digest": digest(settings), "benchmark": str(repository)}
    methods = METHODS
    if settings.get("apollo_pi") is not None:
        methods = ("fixed_apollo_pi", *METHODS[1:])
        manifest["methods"] = list(methods)
    total = len(METRICS) * len(methods)
    if max_active is not None and (type(max_active) is not int or max_active < 1):
        raise ValueError("max_active must be a positive integer")
    active = {}
    with run_owner(root / ".supervisor"):
        owner_path = root / "owner.json"
        if owner_path.exists() and _read(owner_path)["manifest"] != manifest:
            raise ValueError("Campaign files changed; checkpoint resume requires the same binding")
        write_json(owner_path, {"manifest": manifest, "pid": os.getpid(), "max_active": max_active})
        next_report = 0
        while True:
            now = time.time()
            for task, method, folder in _cells(root, methods):
                key = (task, method)
                process = active.get(key)
                if process is not None and process.poll() is None:
                    continue
                if (folder / RETRY_FAILURE).is_file():
                    active.pop(key, None)
                    continue
                path = folder / "attempts.json"
                previous = _read(path) if path.is_file() else {}
                attempt = previous.get("attempt", 0)
                if process is not None:
                    active.pop(key)
                    if process.returncode == 0 and (folder / "summary.json").is_file():
                        write_json(path, {"status": "finished", "attempt": attempt, "exit_code": 0})
                        continue
                    status = "retry" if attempt <= len(RETRY_SECONDS) else "failed"
                    previous = {
                        "status": status,
                        "attempt": attempt,
                        "exit_code": process.returncode,
                        "retry_at": now + RETRY_SECONDS[min(attempt - 1, len(RETRY_SECONDS) - 1)],
                    }
                    write_json(path, previous)
                if (
                    (folder / "summary.json").is_file()
                    or previous.get("status") == "failed"
                    or previous.get("retry_at", 0) > now
                ):
                    continue
                if attempt > len(RETRY_SECONDS):
                    write_json(path, previous | {"status": "failed"})
                    continue
                if max_active is not None and len(active) >= max_active:
                    continue
                folder.mkdir(parents=True, mode=0o700, exist_ok=True)
                with (folder / f"attempt-{attempt + 1:02d}.log").open("ab") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "run",
                            "--task",
                            task,
                            "--method",
                            method,
                            "--skydiscover",
                            str(repository),
                            "--config",
                            str(config),
                            "--output",
                            str(folder),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                active[key] = proc
                write_json(path, {"status": "running", "attempt": attempt + 1, "pid": proc.pid})
            snapshot = _state(root)
            write_json(root / "status.json", snapshot)
            terminal = snapshot["complete"] + snapshot["failed"] + snapshot["unscored"]
            if terminal == total or now >= next_report:
                with (root / "monitor.jsonl").open("a", encoding="utf-8") as report:
                    report.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
                next_report = now + CHECK_SECONDS
            if terminal == total:
                return 0 if snapshot["complete"] == terminal else 1
            time.sleep(10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "supervise", "status"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=METRICS)
    parser.add_argument("--method", choices=(*METHODS, "fixed_apollo_pi"))
    parser.add_argument("--skydiscover", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--max-active", type=int)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps(_state(args.output), indent=2))
        return 0
    if args.skydiscover is None or args.config is None:
        parser.error("run and supervise require --skydiscover and --config")
    if args.command == "supervise":
        return supervise(
            args.output.resolve(),
            args.skydiscover.resolve(),
            args.config.resolve(),
            max_active=args.max_active,
        )
    if args.task is None or args.method is None:
        parser.error("run requires --task and --method")
    try:
        summary = run_cell(
            task_id=args.task,
            method=args.method,
            repository=args.skydiscover,
            output=args.output,
            settings=_read(args.config),
            api_key=os.environ[CREDENTIAL],
        )
    except OutputRetryExhausted as exc:
        write_json(
            args.output / RETRY_FAILURE,
            {
                "stage": exc.stage,
                "round": exc.logical_round,
                "attempts_used": exc.attempts,
            },
        )
        print(str(exc), file=sys.stderr, flush=True)
        return 1
    print(
        json.dumps(
            {
                "task": args.task,
                "method": args.method,
                "solves_used": summary["solves_used"],
                "solver_attempts": summary.get("solver_attempts", summary["solves_used"]),
                "selected": summary["best"] is not None,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

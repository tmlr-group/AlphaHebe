"""Serial, model-free validation of unchanged official seeds and verifiers.

One process owns the lock. Every attempt gets a new retained record, including
failures; completed tasks can be skipped on continuation. This is integration
validation, not an RSI result or permission to change scientific settings.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import threading
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import psutil
from alphadiana.benchmarks.evox import _codec as _evox_native_codec
from alphadiana.benchmarks.evox.catalog import validate_native_task
from alphadiana.benchmarks.evox.scorer import _evaluate_original
from alphadiana.harness.native_program import NativeProgramConfig, NativePythonRunner

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.evox import resolve_catalog_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--python", required=True)
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--authority", default="search")
    args = parser.parse_args()
    config = NativeProgramConfig(
        python=args.python,
        timeout_seconds=600,
        memory_mb=4096,
        host_free_memory_mb=1024,
        request_bytes=128 * 1024**2,
        output_bytes=128 * 1024**2,
        file_bytes=32 * 1024**2,
    )
    catalog_bytes = args.catalog.read_bytes()
    catalog = json.loads(catalog_bytes)
    tasks = [row for row in catalog["tasks"] if args.tasks is None or row["id"] in args.tasks]
    if not tasks or (args.tasks is not None and {row["id"] for row in tasks} != set(args.tasks)):
        raise ValueError("Requested preflight tasks are absent from the catalog")
    args.output.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (args.output / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def end_overdue_service():
            # The supervisor is itself task-owned. Kill its exact descendants
            # before itself, including a candidate stuck during verifier work.
            process = psutil.Process(os.getpid())
            for child in reversed(process.children(recursive=True)):
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
            process.kill()

        watchdog = threading.Timer(len(tasks) * 660 + 60, end_overdue_service)
        watchdog.daemon = True
        watchdog.start()
        runner = NativePythonRunner(config)
        runtime = runner.preflight()
        write_json(
            args.output / "owner.json",
            {
                "pid": os.getpid(),
                "purpose": "root-delegated model-free original-seed preflight",
                "config": asdict(config),
                "runtime": runtime,
            },
        )
        failures = 0
        for task in tasks:
            directory = args.output / task["id"]
            directory.mkdir(mode=0o700, exist_ok=True)
            attempts = sorted(directory.glob("attempt-*.json"))
            if (
                args.tasks is None
                and attempts
                and json.loads(attempts[-1].read_text()).get("status") == "complete"
            ):
                continue
            destination = directory / f"attempt-{len(attempts) + 1:03d}.json"
            record = {
                "task_id": task["id"],
                "authority": args.authority,
                "seed_sha256": task["seed_sha256"],
                "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
                "runtime": runtime,
                "started_unix": time.time(),
                "status": "running",
            }
            write_json(destination, record)
            print(
                json.dumps({"task": task["id"], "status": "started", "attempt": str(destination)}),
                flush=True,
            )
            started = time.monotonic()
            session = None
            try:
                resolved = resolve_catalog_task(task, args.catalog.resolve().parent)
                bound = validate_native_task(resolved, args.authority)
                helpers = {
                    name: Path(path).read_text() for name, path in bound["helper_files"].items()
                }
                helpers["evox_codec.py"] = Path(_evox_native_codec.__file__).read_text()
                with runner.start(
                    Path(bound["seed_file"]).read_text(),
                    helper_sources=helpers,
                    dispatch_module="evox_codec",
                ) as session:
                    metrics, artifacts, proxy = _evaluate_original(bound, session)
                record.update(
                    status="complete",
                    metrics=metrics,
                    artifacts=artifacts,
                    candidate_calls=proxy.calls,
                    candidate_errors=proxy.errors,
                    peak_rss_bytes=session.peak_rss_bytes,
                )
            except Exception as exc:
                failures += 1
                record.update(
                    status="failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    traceback=traceback.format_exc(),
                    peak_rss_bytes=getattr(session, "peak_rss_bytes", None),
                )
            record.update(wall_seconds=time.monotonic() - started, finished_unix=time.time())
            write_json(destination, record)
            print(
                json.dumps(
                    {
                        key: record.get(key)
                        for key in ("task_id", "status", "metrics", "wall_seconds", "error")
                    }
                ),
                flush=True,
            )
        watchdog.cancel()
        return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CONSTRUCTED full-five-CSV transport probe, never a learned/RSI result."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import threading
import time
import traceback
from pathlib import Path

import psutil
from alphadiana.benchmarks.evox import _codec as _evox_native_codec
from alphadiana.benchmarks.evox.catalog import validate_native_task
from alphadiana.benchmarks.evox.scorer import _evaluate_original
from alphadiana.harness.native_program import NativeProgramConfig, NativePythonRunner

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.evox import resolve_catalog_task

SOURCE = (
    "class Evolved:\n    def reorder(self, frame, **kwargs):\n        return frame.copy(), None\n"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Constructed probe evidence already exists; do not overwrite it")
    catalog_bytes = args.catalog.read_bytes()
    task = next(row for row in json.loads(catalog_bytes)["tasks"] if row["id"] == "llm_sql")
    bound = validate_native_task(
        resolve_catalog_task(task, args.catalog.resolve().parent), "search"
    )
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output.parent.parent / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def end_overdue_probe():
            process = psutil.Process(os.getpid())
            for child in reversed(process.children(recursive=True)):
                with contextlib.suppress(psutil.NoSuchProcess):
                    child.kill()
            process.kill()

        watchdog = threading.Timer(720, end_overdue_probe)
        watchdog.daemon = True
        watchdog.start()
        config = NativeProgramConfig(
            python=args.python,
            timeout_seconds=600,
            memory_mb=4096,
            host_free_memory_mb=1024,
            request_bytes=128 * 1024**2,
            output_bytes=128 * 1024**2,
            file_bytes=32 * 1024**2,
        )
        runner = NativePythonRunner(config)
        record = {
            "purpose": "CONSTRUCTED identity DataFrame adapter/case-coverage probe ONLY",
            "not_a_result_for": ["official seed", "RSI", "learned solution", "paper comparison"],
            "source": SOURCE,
            "source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
            "catalog_sha256": hashlib.sha256(catalog_bytes).hexdigest(),
            "runtime": runner.preflight(),
            "status": "running",
            "started_unix": time.time(),
        }
        write_json(args.output, record)
        helpers = {name: Path(path).read_text() for name, path in bound["helper_files"].items()}
        helpers["evox_codec.py"] = Path(_evox_native_codec.__file__).read_text()
        started, session = time.monotonic(), None
        try:
            with runner.start(
                SOURCE, helper_sources=helpers, dispatch_module="evox_codec"
            ) as session:
                metrics, artifacts, proxy = _evaluate_original(bound, session)
            record.update(
                status="complete",
                metrics=metrics,
                artifacts=artifacts,
                candidate_calls=proxy.calls,
                candidate_errors=proxy.errors,
                peak_rss_bytes=session.peak_rss_bytes,
                all_five_cases_observed=proxy.calls == 5 and not proxy.errors,
            )
        except Exception as exc:
            record.update(
                status="failed",
                error_type=type(exc).__name__,
                error=str(exc),
                traceback=traceback.format_exc(),
                peak_rss_bytes=getattr(session, "peak_rss_bytes", None),
            )
        record.update(wall_seconds=time.monotonic() - started, finished_unix=time.time())
        write_json(args.output, record)
        print(json.dumps(record), flush=True)
        watchdog.cancel()
        return 0 if record.get("all_five_cases_observed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

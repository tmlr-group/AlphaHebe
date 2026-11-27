"""At most ten candidate-session seconds on the failed beer.csv call only.

This is fault isolation, not benchmark quality, an official-seed rerun or RSI.
The first 277-second table is never executed by this diagnostic.
"""

import argparse
import fcntl
import json
import time
from pathlib import Path

import pandas as pd
from alphadiana.benchmarks.evox import _codec as _evox_native_codec
from alphadiana.benchmarks.evox._codec import Codec
from alphadiana.benchmarks.evox.catalog import validate_native_task
from alphadiana.harness.native_program import NativeProgramConfig, NativePythonRunner

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.diana.benchmarks.evox import resolve_catalog_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Do not overwrite a diagnostic attempt")
    task = next(
        row for row in json.loads(args.catalog.read_text())["tasks"] if row["id"] == "llm_sql"
    )
    bound = validate_native_task(
        resolve_catalog_task(task, args.catalog.resolve().parent), "search"
    )
    dataset = Path(bound["evaluator_file"]).parent / "datasets" / "beer.csv"
    with (args.output.parent.parent / ".owner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frame = pd.read_csv(dataset)
        codec = Codec()
        request = {
            "function": "Evolved.reorder",
            "args": codec.encode((frame,)),
            "kwargs": codec.encode(
                {
                    "early_stop": 100000,
                    "distinct_value_threshold": 0.7,
                    "row_stop": 4,
                    "col_stop": 2,
                    "col_merge": [["beer/beerId", "beer/name"]],
                }
            ),
        }
        config = NativeProgramConfig(
            python=args.python,
            timeout_seconds=10,
            memory_mb=4096,
            host_free_memory_mb=1024,
            request_bytes=128 * 1024**2,
            output_bytes=128 * 1024**2,
            file_bytes=32 * 1024**2,
        )
        runner = NativePythonRunner(config)
        helpers = {name: Path(path).read_text() for name, path in bound["helper_files"].items()}
        helpers["evox_codec.py"] = Path(_evox_native_codec.__file__).read_text()
        record = {
            "purpose": "BOUNDED FAULT DIAGNOSTIC ONLY, no quality or RSI score",
            "seed_sha256": bound["seed_sha256"],
            "dataset": str(dataset),
            "rows": len(frame),
            "candidate_session_limit_seconds": 10,
            "runtime": runner.identity,
            "status": "running",
        }
        write_json(args.output, record)
        started = time.monotonic()
        try:
            with runner.start(
                Path(bound["seed_file"]).read_text(),
                helper_sources=helpers,
                dispatch_module="evox_codec",
            ) as session:
                result = session.call(request)
                record.update(
                    status="finished",
                    candidate_error=result.candidate_error,
                    peak_rss_bytes=session.peak_rss_bytes,
                    initialization_error=session.initialization_error,
                )
                if result.candidate_error:
                    try:
                        record["diagnostic"] = json.loads(result.candidate_error)
                    except ValueError:
                        record["exception_category"] = (
                            "unresolved; bounded candidate limit or plain verdict"
                        )
                else:
                    record["exception_category"] = "not reproduced in bounded second-table call"
        except Exception as exc:
            record.update(status="machinery_failed", error_type=type(exc).__name__, error=str(exc))
        record["wall_seconds"] = time.monotonic() - started
        write_json(args.output, record)
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()

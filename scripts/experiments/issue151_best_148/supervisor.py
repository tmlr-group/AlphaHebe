"""One systemd-owned supervisor for the complete, frozen 148-cell manifest."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True))
    temporary.chmod(0o600)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    campaign = read(root / "campaign.json")
    for name, expected in (campaign["source_sha256"] | campaign["config_sha256"]).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Campaign source changed: {name}")
    cells = campaign["cells"]
    ids = [c["id"] for c in cells]
    if len(ids) != 148 or len(set(ids)) != 148:
        raise ValueError("Expected exactly 148 unique cells")
    if sum(c["row"]["suite"] == "math" for c in cells) != 108:
        raise ValueError("Expected exactly 108 math cells")
    with (root / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = {}
        failed = {}
        attempts = {}
        next_start = {}
        logs = []
        while True:
            for identity, process in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                active.pop(identity)
                if code:
                    failed[identity] = code
                    next_start[identity] = time.time() + min(
                        600, 30 * 2 ** min(attempts[identity], 4)
                    )
            status = []
            for cell in cells:
                identity = cell["id"]
                output = Path(cell["output"])
                summary = output / "summary.json"
                if summary.exists():
                    result = read(summary)
                    status.append(
                        {
                            "id": identity,
                            "status": result["status"],
                            "valid_solves": result["valid_solves"],
                            "solves_used": result["solves_used"],
                            "best_raw": result["best"]["verdict"]["feedback"]["raw_metric"]
                            if result["best"]
                            else None,
                        }
                    )
                    continue
                if (
                    identity not in active
                    and attempts.get(identity, 0) < 4
                    and time.time() >= next_start.get(identity, 0)
                ):
                    attempts[identity] = attempts.get(identity, 0) + 1
                    if attempts[identity] <= 4:
                        path = root / "logs" / (identity + f".attempt-{attempts[identity]:02d}.log")
                        log = path.open("ab", buffering=0)
                        logs.append(log)
                        environment = os.environ | {
                            "PATH": "/home/xiaofeng/.local/bin:/usr/bin:/bin",
                            "OMP_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1",
                            "HF_HUB_OFFLINE": "1",
                            "HF_DATASETS_OFFLINE": "1",
                            "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                            "CUDA_VISIBLE_DEVICES": "",
                            "DOCKER_HOST": "unix:///run/user/1003/alphahebe-ale.sock",
                            "ALE_BENCH_DATA": campaign["ale_data"],
                            "ALE_BENCH_CACHE": str(root / "ale-cache"),
                        }
                        for name in (
                            "PYTHONPATH",
                            "HTTP_PROXY",
                            "HTTPS_PROXY",
                            "ALL_PROXY",
                            "http_proxy",
                            "https_proxy",
                            "all_proxy",
                        ):
                            environment.pop(name, None)
                        active[identity] = subprocess.Popen(
                            [
                                campaign["python"],
                                "-I",
                                "-B",
                                "-u",
                                str(root / "runner.py"),
                                "--cell",
                                str(root / "cells" / (identity + ".json")),
                            ],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=environment,
                            cwd=root,
                        )
                state = (
                    "running"
                    if identity in active
                    else ("needs_attention" if attempts.get(identity, 0) >= 4 else "retry_wait")
                )
                status.append(
                    {
                        "id": identity,
                        "status": state,
                        "attempt": attempts.get(identity, 0),
                        "pid": active[identity].pid if identity in active else None,
                        "last_exit": failed.get(identity),
                    }
                )
            report = {
                "at": time.time(),
                "owner_pid": os.getpid(),
                "total": 148,
                "counts": {
                    s: sum(r["status"] == s for r in status)
                    for s in [
                        "running",
                        "complete",
                        "finished_unscored",
                        "retry_wait",
                        "needs_attention",
                    ]
                },
                "cells": status,
            }
            save(root / "status.json", report)
            if report["counts"]["complete"] + report["counts"]["finished_unscored"] == 148:
                save(root / "finished.json", report)
                if report["counts"]["complete"] == 148:
                    save(root / "complete.json", report)
                return
            time.sleep(30)


if __name__ == "__main__":
    main()

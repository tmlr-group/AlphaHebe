"""Reclaim only containers created by a dedicated, one-shot Diana worker.

Pinned Diana names Docker controllers with its PID. A forced Ray cancellation
cannot run that worker's Python finally blocks, so its caller keeps this lease.
"""

import json
import os
import re
import subprocess
from pathlib import Path


def record_worker(directory):
    path = Path(directory) / "opencode-worker.json"
    with path.open("x") as target:
        json.dump({"pid": os.getpid()}, target)


def cleanup_worker(directory):
    path = Path(directory) / "opencode-worker.json"
    if not path.exists():
        return
    record = json.loads(path.read_text())
    if set(record) != {"pid"} or type(record["pid"]) is not int or record["pid"] <= 0:
        raise ValueError("invalid one-shot OpenCode worker lease")
    prefix = f"alphadiana-opencode-{record['pid']}-"
    listing = subprocess.check_output(
        [
            "docker",
            "ps",
            "-a",
            "--no-trunc",
            "--filter",
            "label=alphadiana.component=opencode-controller",
            "--filter",
            f"name=^/{prefix}",
            "--format",
            "{{.ID}} {{.Names}}",
        ],
        text=True,
        timeout=20,
    )
    for row in listing.splitlines():
        identity, name = row.split()
        if not re.fullmatch(r"[a-f0-9]{64}", identity) or not re.fullmatch(
            prefix + r"[0-9]+", name
        ):
            raise ValueError("container does not belong to the leased OpenCode worker")
        subprocess.run(
            ["docker", "rm", "-f", identity], check=True, timeout=30, stdout=subprocess.DEVNULL
        )

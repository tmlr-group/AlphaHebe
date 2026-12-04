"""Queue CLI container starts below the unprivileged kernel keyring quota.

All scientific requests, images and sandbox guards remain unchanged. The owned
ALE API has priority headroom; foreground model sessions retain their locks and
stdio after admission. Only this campaign's private wrapper calls this module.
"""

import fcntl
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from uuid import uuid4


def limit_for(arguments, maximum):
    if any("fa8b0225d6c52" in value or "alphahebe-pi:" in value for value in arguments):
        reserve = 80
    elif any("python:3.11-slim" in value for value in arguments):
        reserve = 48
    else:
        reserve = 40
    return max(1, maximum - reserve)


def used_keys(uid, path=Path("/proc/key-users")):
    for line in path.read_text().splitlines():
        owner, fields = line.split(":", 1)
        if int(owner.strip()) == uid:
            return int(fields.split()[2].split("/")[0])
    return 0


def launch(prefix, arguments, profile, *, diagnostic=False):
    """Hold a startup mutex until OCI has created the new container's keyring."""
    maximum = int(Path("/proc/sys/kernel/keys/maxkeys").read_text())
    # A qualified, no-model MCP preflight owns at most one sandbox and leaves
    # sixteen keys free. Production priorities retain their original reserves.
    limit = max(1, maximum - 16) if diagnostic else limit_for(arguments, maximum)
    folder = profile / "admissions"
    folder.mkdir(exist_ok=True, mode=0o700)
    token = uuid4().hex
    receipt = folder / (token + ".json")
    record = {"at": time.time(), "pid": os.getpid(), "limit": limit, "state": "waiting"}
    receipt.write_text(json.dumps(record))
    child = None

    def forward(sig, _frame):
        if child is not None and child.poll() is None:
            child.send_signal(sig)
        else:
            raise SystemExit(128 + sig)

    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    with (profile / "admission.lock").open("a") as lock:
        while True:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if used_keys(os.getuid()) < limit:
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(1)
        command = list(arguments)
        if "--cidfile" in command:
            cidfile = Path(command[command.index("--cidfile") + 1])
        else:
            inline = next((x for x in command if x.startswith("--cidfile=")), None)
            cidfile = Path(inline.split("=", 1)[1]) if inline else folder / (token + ".cid")
            if inline is None:
                command[1:1] = ["--cidfile", str(cidfile)]
        child = subprocess.Popen([*prefix, *command])
        while child.poll() is None:
            if cidfile.exists():
                identity = cidfile.read_text().strip()
                if re.fullmatch("[a-f0-9]{64}", identity):
                    result = subprocess.run(
                        [*prefix, "inspect", "--format", "{{.State.Running}}", identity],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if result.returncode == 0 and result.stdout.strip() == "true":
                        record.update(state="running", container_id=identity)
                        break
            time.sleep(0.2)
        record["admitted_at"] = time.time()
        receipt.write_text(json.dumps(record))
    code = child.wait()
    record.update(state="exited", exit_code=code, finished_at=time.time())
    receipt.write_text(json.dumps(record))
    return code if code >= 0 else 128 - code

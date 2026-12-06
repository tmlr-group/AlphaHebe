"""Identify a local process by PID and start time, including PID reuse checks."""

import os
from pathlib import Path


def process_identity(pid=None, *, proc=Path("/proc")):
    pid = os.getpid() if pid is None else pid
    if not proc.exists() and pid == os.getpid():
        return {"pid": pid, "start_ticks": None}
    fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
    return {"pid": pid, "start_ticks": int(fields[19])}


def process_alive(saved, *, proc=Path("/proc")):
    try:
        if not proc.exists() and saved["start_ticks"] is None:
            os.kill(saved["pid"], 0)
            return True
        fields = (proc / str(saved["pid"]) / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] in {"Z", "X"}:
            return False
        return process_identity(saved["pid"], proc=proc) == saved
    except (OSError, ValueError, IndexError):
        return False

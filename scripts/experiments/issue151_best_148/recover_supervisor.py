"""Adopt healthy workers and recover stopped cells after an explicit handoff.

The previous controller must be stopped or exited. Its healthy workers retain
all live model sessions. This controller owns subsequent launches and reporting.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import platform
import signal
import subprocess
import time
from pathlib import Path
from uuid import uuid4


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True))
    temporary.chmod(0o600)
    temporary.replace(path)


def process(pid, *, proc=Path("/proc")):
    try:
        fields = (proc / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": pid, "state": fields[0], "start_ticks": int(fields[19])}
    except (OSError, ValueError, IndexError):
        return None


def same_process(saved, *, proc=Path("/proc")):
    current = process(saved["pid"], proc=proc)
    return bool(
        current
        and current["state"] not in {"Z", "X"}
        and current["start_ticks"] == saved["start_ticks"]
    )


def linux_syscall(number, *arguments):
    # This historical Python was compiled against headers without the pidfd
    # wrappers; the deployment kernel nevertheless supports both syscalls.
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("PID identity pinning is unavailable on this platform")
    library = ctypes.CDLL(None, use_errno=True)
    library.syscall.restype = ctypes.c_long
    result = library.syscall(number, *arguments)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def open_pidfd(pid):
    return os.pidfd_open(pid) if hasattr(os, "pidfd_open") else linux_syscall(434, pid, 0)


def signal_pidfd(descriptor, sig):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(descriptor, sig)
    else:
        linux_syscall(424, descriptor, sig, ctypes.c_void_p(), 0)


def send_signal(saved, sig):
    """Pin the process identity while signalling; PID reuse cannot hit another job."""
    try:
        descriptor = open_pidfd(saved["pid"])
    except ProcessLookupError:
        return False
    try:
        if not same_process(saved):
            return False
        signal_pidfd(descriptor, sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        os.close(descriptor)


def wait_stopped(saved, *, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        current = process(saved["pid"])
        if current is None or current["start_ticks"] != saved["start_ticks"]:
            return False
        if current["state"] in {"T", "t"}:
            return True
        time.sleep(0.01)
    return False


def previous_owner_released(handoff, *, proc=Path("/proc")):
    old = process(handoff["previous_pid"], proc=proc)
    return (
        old is None
        or old["start_ticks"] != handoff["previous_start_ticks"]
        or old["state"] in {"T", "t", "Z", "X"}
    )


def in_previous_unit(saved, unit):
    try:
        return unit in (Path("/proc") / str(saved["pid"]) / "cgroup").read_text()
    except FileNotFoundError:
        return False


def discover_workers(root, cells, *, proc=Path("/proc")):
    expected = {str(root / "cells" / (c["id"] + ".json")): c["id"] for c in cells}
    found = {}
    for folder in proc.iterdir():
        if not folder.name.isdigit():
            continue
        try:
            if folder.stat().st_uid != os.getuid():
                continue
            argv = (folder / "cmdline").read_bytes().decode().split("\0")
        except (OSError, UnicodeError):
            continue
        if (
            not argv
            or argv[0] != str(root / "env/bin/python")
            or str(root / "runner.py") not in argv
            or "--cell" not in argv
        ):
            continue
        index = argv.index("--cell") + 1
        if index >= len(argv) or argv[index] not in expected:
            continue
        current = process(int(folder.name), proc=proc)
        if current is None or current["state"] in {"Z", "X"}:
            continue
        identity = expected[argv[index]]
        if identity in found:
            raise RuntimeError(f"Multiple live workers for {identity}")
        found[identity] = current
    return found


def progress(output):
    return (
        len(list(output.rglob("solve-*/verdict.json"))),
        len(list(output.glob("measurement-*/public.json"))),
    )


def safe_generation_checkpoint(output):
    """Only migrate a paid, saved response before its logical solve completes."""
    dispatches = list(output.rglob("solve-*/attempt-*/dispatch.json"))
    if not dispatches:
        return False
    if any(not p.with_name("generation.json").exists() for p in dispatches):
        return False
    for dispatch in dispatches:
        generation = dispatch.with_name("generation.json")
        logical_verdict = dispatch.parent.parent / "verdict.json"
        if not logical_verdict.exists() and generation.exists():
            return True
    return False


def child_environment(root, campaign):
    profile = read(root / "recovery-runtime.json")
    environment = os.environ | {
        "PATH": profile["bin_dir"] + ":/home/xiaofeng/.local/bin:/usr/bin:/bin",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "CUDA_VISIBLE_DEVICES": "",
        "DOCKER_HOST": profile["docker_host"],
        "HEBE148_RUNTIME_ROOT": str(root),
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
    return environment


def restart_state(saved, new_progress, *, now):
    """A poll is never a launch. Genuine completed work resets failure backoff."""
    failed = saved.get("consecutive_failures", 0)
    if list(new_progress) != saved.get("progress"):
        failed = 0
    failed += 1
    return saved | {
        "consecutive_failures": failed,
        "progress": list(new_progress),
        "retry_at": now + min(600, 30 * 2 ** min(failed - 1, 4)),
    }


def reap_orphan_pools(root):
    """Release only private ALE pools whose entire temporary workspace is gone."""
    profile = read(root / "recovery-runtime.json")
    podman = str(Path(profile["bin_dir"]) / "podman")
    rows = json.loads(
        subprocess.check_output([podman, "ps", "--all", "--format", "json"], text=True, timeout=30)
    )
    if not rows:
        return
    items = json.loads(
        subprocess.check_output(
            [podman, "inspect", *[x["Id"] for x in rows]], text=True, timeout=60
        )
    )
    removed = []
    for item in items:
        temporary = [
            m["Source"] for m in item.get("Mounts", []) if m.get("Source", "").startswith("/tmp/")
        ]
        if (
            "sleep infinity" in " ".join(item.get("Args", []))
            and temporary
            and all(not Path(p).exists() for p in temporary)
        ):
            result = subprocess.run(
                [podman, "rm", "--force", item["Id"]],
                capture_output=True,
                timeout=30,
            )
            removed.append({"id": item["Id"], "returncode": result.returncode})
    if removed:
        save(
            root / "orphan-cleanups" / (uuid4().hex + ".json"),
            {
                "at": time.time(),
                "reason": "Private ALE source and scratch paths are gone",
                "containers": removed,
            },
        )


def rebalance(handoff, adopted_count):
    # Reduce the draining allocation first, then grow the replacement. The API
    # retains one CPU and 2 GiB outside these 63 CPU / 498 GiB controller totals.
    old_cpu = max(100, round(6300 * adopted_count / 148))
    old_memory = max(2, (498 * adopted_count + 147) // 148)
    for unit, cpu, memory in [
        (handoff["previous_unit"], old_cpu, old_memory),
        (handoff["current_unit"], 6300 - old_cpu, 498 - old_memory),
    ]:
        subprocess.run(
            [
                "systemctl",
                "--user",
                "set-property",
                unit,
                f"CPUQuota={cpu}%",
                f"MemoryMax={memory}G",
            ],
            check=True,
            timeout=30,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    handoff = read(root / "handoff-epoch3.json")
    campaign = read(root / "campaign.json")
    if (
        handoff["previous_unit"] != "hebe-best148-20261203.service"
        or handoff["current_unit"] != "hebe-best148-epoch3.service"
    ):
        raise ValueError("Controller handoff exceeds this campaign's service scope")
    for name, expected in (campaign["source_sha256"] | campaign["config_sha256"]).items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen binding changed: {name}")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != handoff["controller_sha256"]:
        raise ValueError("Recovery controller differs from handoff")
    for name, expected in handoff["runtime_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Qualified runtime binding changed: {name}")
    cells = campaign["cells"]
    if len(cells) != 148 or len({c["id"] for c in cells}) != 148:
        raise ValueError("Expected 148 distinct frozen cells")
    with (root / ".supervisor-epoch3.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not previous_owner_released(handoff):
            raise RuntimeError("Previous controller is still executing")
        active = discover_workers(root, cells)
        adopted = {
            identity
            for identity, item in active.items()
            if in_previous_unit(item, handoff["previous_unit"])
        }
        draining = {}
        for identity in adopted:
            receipt = root / "checkpoint-migrations" / (identity + ".json")
            if (
                receipt.exists()
                and read(receipt)["pid"] == active[identity]["pid"]
                and read(receipt).get("start_ticks") == active[identity]["start_ticks"]
            ):
                draining[identity] = read(receipt)["at"]
                current = process(active[identity]["pid"])
                if current and current["state"] in {"T", "t"}:
                    send_signal(active[identity], signal.SIGINT)
                    send_signal(active[identity], signal.SIGCONT)
        children = {}
        state_path = root / "controller-epoch3-state.json"
        state = read(state_path) if state_path.exists() else {}
        for cell in cells:
            identity = cell["id"]
            state.setdefault(
                identity,
                {
                    "launches": 0,
                    "consecutive_failures": 0,
                    "progress": list(progress(Path(cell["output"]))),
                    "retry_at": 0,
                },
            )
        save(
            root / "owner-epoch3.json",
            {
                "pid": os.getpid(),
                "process": process(os.getpid()),
                "adopted": active,
                "at": time.time(),
            },
        )
        environment = child_environment(root, campaign)
        last_adopted = None
        next_cleanup = 0
        while True:
            unit_pid = int(
                subprocess.check_output(
                    [
                        "systemctl",
                        "--user",
                        "show",
                        handoff["previous_unit"],
                        "-p",
                        "MainPID",
                        "--value",
                    ],
                    text=True,
                ).strip()
                or 0
            )
            if unit_pid not in (0, handoff["previous_pid"]) or not previous_owner_released(handoff):
                save(root / "ownership-conflict.json", {"at": time.time()})
                time.sleep(30)
                continue
            if adopted and len(adopted) != last_adopted:
                rebalance(handoff, len(adopted))
                last_adopted = len(adopted)
            if time.time() >= next_cleanup:
                try:
                    reap_orphan_pools(root)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    save(
                        root / "cleanup-warning.json",
                        {
                            "at": time.time(),
                            "type": type(exc).__name__,
                        },
                    )
                next_cleanup = time.time() + 60
            for identity, saved in list(active.items()):
                child = children.get(identity)
                ended = child.poll() is not None if child else not same_process(saved)
                if ended:
                    active.pop(identity)
                    children.pop(identity, None)
                    adopted.discard(identity)
                    cell = next(c for c in cells if c["id"] == identity)
                    if identity in draining:
                        draining.pop(identity)
                        state[identity]["retry_at"] = 0
                    elif not (Path(cell["output"]) / "summary.json").exists():
                        state[identity] = restart_state(
                            state[identity], progress(Path(cell["output"])), now=time.time()
                        )
            for identity in list(adopted):
                item = active.get(identity)
                if not item:
                    continue
                cell = next(c for c in cells if c["id"] == identity)
                output = Path(cell["output"])
                if identity in draining:
                    if time.time() - draining[identity] > 120 and same_process(item):
                        send_signal(item, signal.SIGTERM)
                        send_signal(item, signal.SIGCONT)
                    continue
                if safe_generation_checkpoint(output):
                    send_signal(item, signal.SIGSTOP)
                    if wait_stopped(item) and safe_generation_checkpoint(output):
                        # The completed response is durable and the logical
                        # solve is unfinished. No solver/proposer request can
                        # be active in this synchronous measurement block.
                        save(
                            root / "checkpoint-migrations" / (identity + ".json"),
                            {
                                "at": time.time(),
                                "pid": item["pid"],
                                "start_ticks": item["start_ticks"],
                                "reason": (
                                    "Saved generation; resume unfinished solve in isolated runtime"
                                ),
                            },
                        )
                        send_signal(item, signal.SIGINT)
                        send_signal(item, signal.SIGCONT)
                        draining[identity] = time.time()
                    elif same_process(item):
                        send_signal(item, signal.SIGCONT)
            rows = []
            for cell in cells:
                identity = cell["id"]
                summary = Path(cell["output"]) / "summary.json"
                if summary.exists():
                    result = read(summary)
                    rows.append(
                        {
                            "id": identity,
                            "status": result["status"],
                            "solves_used": result["solves_used"],
                            "valid_solves": result["valid_solves"],
                        }
                    )
                    continue
                saved = state[identity]
                if identity not in active and time.time() >= saved["retry_at"]:
                    if saved["consecutive_failures"] < 10:
                        number = saved["launches"] + 1
                        log_path = root / "logs" / (identity + f".recovery-{number:04d}.log")
                        with log_path.open("ab", buffering=0) as log:
                            child = subprocess.Popen(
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
                        current = process(child.pid)
                        if current is not None:
                            active[identity] = current
                            children[identity] = child
                        saved["launches"] = number
                status = (
                    "running"
                    if identity in active
                    else (
                        "needs_attention" if saved["consecutive_failures"] >= 10 else "retry_wait"
                    )
                )
                rows.append(
                    {
                        "id": identity,
                        "status": status,
                        "pid": active[identity]["pid"] if identity in active else None,
                        "owner_epoch": 3,
                        "source_revision": handoff.get("source_revision", 3),
                        "adopted": identity in adopted,
                        "recovery_launches": saved["launches"],
                        "consecutive_failures": saved["consecutive_failures"],
                    }
                )
            counts = {
                name: sum(x["status"] == name for x in rows)
                for name in (
                    "running",
                    "complete",
                    "finished_unscored",
                    "retry_wait",
                    "needs_attention",
                )
            }
            save(state_path, state)
            save(
                root / "status.json",
                {
                    "at": time.time(),
                    "owner_pid": os.getpid(),
                    "owner_epoch": 3,
                    "source_revision": handoff.get("source_revision", 3),
                    "total": 148,
                    "counts": counts,
                    "cells": rows,
                },
            )
            if not adopted and not (root / "previous-owner-released.json").exists():
                subprocess.run(
                    ["systemctl", "--user", "stop", handoff["previous_unit"]],
                    check=True,
                    timeout=120,
                )
                subprocess.run(
                    [
                        "systemctl",
                        "--user",
                        "set-property",
                        handoff["current_unit"],
                        "CPUQuota=6300%",
                        "MemoryMax=498G",
                        "TasksMax=15000",
                    ],
                    check=True,
                    timeout=30,
                )
                save(root / "previous-owner-released.json", {"at": time.time()})
            if counts["complete"] + counts["finished_unscored"] == 148 and not active:
                subprocess.run(
                    ["systemctl", "--user", "stop", "hebe-best148-api-epoch3.service"],
                    check=True,
                    timeout=120,
                )
                save(root / "finished.json", {"at": time.time(), "counts": counts})
                return
            time.sleep(5)


if __name__ == "__main__":
    main()

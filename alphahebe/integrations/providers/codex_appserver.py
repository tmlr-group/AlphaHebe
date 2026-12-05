"""One native Codex turn under an already-applied OS isolation boundary."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time


def run_turn(command, *, environment, output, prompt, model, effort, deadline, events, errors):
    """Delegate to the caller's Seatbelt or Linux namespace boundary.

    The caller's command MUST apply its concrete OS profile before app-server.
    This function never selects an unrestricted process or suppresses managed
    policy. A server that refuses external enforcement fails before generation.
    """
    import psutil

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errors,
        env=environment,
        cwd=output,
        start_new_session=True,
    )
    messages = queue.Queue()

    def read():
        try:
            while line := process.stdout.readline(8_000_001):
                events.write(line)
                events.flush()
                if len(line) > 8_000_000:
                    messages.put(ValueError("Unbounded native Codex notification"))
                    return
                messages.put(json.loads(line))
        except (OSError, ValueError) as error:
            messages.put(error)
        finally:
            messages.put(None)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    notifications = []
    serial = 0

    def send(value):
        try:
            process.stdin.write((json.dumps(value) + "\n").encode())
            process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError("Native Codex app-server exited before turn completion") from error

    def receive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, 0)
        try:
            value = messages.get(timeout=remaining)
        except queue.Empty:
            raise subprocess.TimeoutExpired(command, remaining) from None
        if value is None:
            raise RuntimeError("Native Codex app-server exited before turn completion")
        if isinstance(value, Exception):
            raise value
        if "method" in value and "id" in value:
            # Model requests for approval, interactive input or credentials have
            # no authority in this autonomous proposal. Never supply host data.
            send(
                {
                    "id": value["id"],
                    "error": {
                        "code": -32000,
                        "message": "Interactive requests are unavailable in the isolated proposer",
                    },
                }
            )
        return value

    def rpc(method, params):
        nonlocal serial
        serial += 1
        send({"id": serial, "method": method, "params": params})
        while True:
            value = receive()
            if value.get("id") == serial and "method" not in value:
                if "error" in value:
                    raise RuntimeError(
                        f"Native Codex rejected {method}; inspect its private events"
                    )
                return value["result"]
            notifications.append(value)

    try:
        rpc("initialize", {"clientInfo": {"name": "alphahebe-local-proposer", "version": "1"}})
        send({"method": "initialized", "params": {}})
        thread = rpc(
            "thread/start", {"cwd": str(output), "model": model, "approvalPolicy": "never"}
        )
        identifier = thread["thread"]["id"]
        turn = rpc(
            "turn/start",
            {
                "threadId": identifier,
                "input": [{"type": "text", "text": prompt}],
                "model": model,
                "effort": effort,
                "approvalPolicy": "never",
                "sandboxPolicy": {"type": "externalSandbox", "networkAccess": "restricted"},
            },
        )
        turn_id = turn["turn"]["id"]
        while True:
            value = notifications.pop(0) if notifications else receive()
            if value.get("method") == "turn/completed":
                params = value["params"]
                if params["threadId"] == identifier and params["turn"]["id"] == turn_id:
                    if params["turn"]["status"] != "completed":
                        raise RuntimeError("Native Codex turn failed; inspect private events")
                    return {"thread_id": identifier, "turn_id": turn_id}
    finally:
        # Release the native server, Code Mode host and tool subprocesses. The
        # broker's independent deadline also closes model access if IPC is lost.
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass  # A sandbox startup failure must retain its original error.
        process.stdout.close()
        psutil.wait_procs(children, timeout=5)
        reader.join(timeout=5)

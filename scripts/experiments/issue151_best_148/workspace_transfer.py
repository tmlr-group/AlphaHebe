"""Transfer the selected Apollo ALE file through the real private Podman CLI.

This is host-owned artifact I/O, not an agent tool or answer-code extraction.
Only a positively identified campaign MCP child may synchronize solution.cpp.
Original exec argv, stdin, stdout, stderr and status are preserved.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import hashlib
import http.client
import io
import json
import os
import signal
import socket
import stat
import subprocess
import tarfile
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from uuid import uuid4

MCP_MODULE = "alphaapollo.reasoning.agents.external.bridge.mcp_server"
MAX_SOURCE = 512 * 1024


def strip_prefix(value, prefix):
    return value[len(prefix) :] if value.startswith(prefix) else value


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True))
    temporary.chmod(0o600)
    temporary.replace(path)


def context(root, config, *, proc=Path("/proc"), pid=None):
    """Resolve a host MCP cwd and its exact experiment/qualified-probe ancestor."""
    pid = os.getppid() if pid is None else pid
    workspace = None
    for _ in range(40):
        if pid <= 1:
            return None
        folder = proc / str(pid)
        try:
            if folder.stat().st_uid != os.getuid():
                return None
            argv = (folder / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
            parent = next(
                int(line.split()[1])
                for line in (folder / "status").read_text().splitlines()
                if line.startswith("PPid:")
            )
            if "-m" in argv and argv[argv.index("-m") + 1] == MCP_MODULE:
                candidate = (folder / "cwd").resolve(strict=True)
                info = candidate.stat()
                if (
                    candidate.name.startswith("hebe148-ale-work-")
                    and candidate.is_dir()
                    and info.st_uid == os.getuid()
                    and not info.st_mode & 0o022
                ):
                    workspace = candidate
            if workspace is not None and str(root / "runner.py") in argv and "--cell" in argv:
                cell_file = Path(argv[argv.index("--cell") + 1])
                if (
                    argv[0] != str(root / "env/bin/python")
                    or cell_file.parent != root / "cells"
                    or cell_file.is_symlink()
                ):
                    return None
                cell = json.loads(cell_file.read_text())
                if (
                    config.get("enabled") is True
                    and cell_file.name == cell["id"] + ".json"
                    and cell["row"]["harness"] == "apollo_pi"
                    and cell["row"]["suite"] == "ale"
                    and Path(cell["output"]) == root / "runs" / cell["id"]
                ):
                    return {"workspace": workspace, "cell_id": cell["id"]}
                return None
            if workspace is not None:
                for script, expected in config.get("preflight_scripts", {}).items():
                    if script in argv and digest(Path(script).read_bytes()) == expected:
                        return {"workspace": workspace, "cell_id": "qualified-export-preflight"}
        except (OSError, ValueError, KeyError, IndexError, StopIteration, UnicodeError):
            return None
        pid = parent
    return None


def exec_container(arguments):
    if not arguments or arguments[0] != "exec":
        return None
    values = {
        "--env",
        "-e",
        "--env-file",
        "--user",
        "-u",
        "--workdir",
        "-w",
        "--detach-keys",
        "--preserve-fds",
    }
    flags = {"--interactive", "-i", "--tty", "-t", "-it", "-ti", "--privileged", "--detach", "-d"}
    index = 1
    while index < len(arguments):
        value = arguments[index]
        if value in values:
            index += 2
        elif value in flags or value.startswith("--") and "=" in value:
            index += 1
        elif value == "--":
            return arguments[index + 1] if index + 1 < len(arguments) else None
        elif value.startswith("-"):
            return None
        else:
            return value
    return None


def workspace_exec(arguments):
    # Only Core's primary tool invocation may synchronize the selected source.
    # Concurrent stream readers and the two-second best-effort spool cleanup
    # must never take this lock or unlink an already exported submission.
    return (
        "alphaapollo-bash" in arguments
        and exec_container(arguments) is not None
        and not any(
            value in {"alphaapollo-read", "alphaapollo-output-sizes"} for value in arguments
        )
    )


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=30)
        self.socket_path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def path_header(metadata, path):
    member = tarfile.TarInfo(metadata["name"])
    mode = metadata["mode"]
    # Podman 3.4 reports the resolved path as linkTarget even for a directory.
    # Distinguish this from a real symlink or a path resolving elsewhere.
    target = metadata.get("linkTarget", "")
    if mode & (1 << 27) or stat.S_ISLNK(mode & 0xFFFF) or target not in {"", path}:
        member.type = tarfile.SYMTYPE
        member.linkname = target
    elif mode & (1 << 31) or stat.S_ISDIR(mode & 0xFFFF):
        member.type = tarfile.DIRTYPE
    else:
        member.type = tarfile.REGTYPE
    return member.tobuf() + b"\0" * 1024


def archive(prefix, source, *, header_only=False):
    """Use the public archive API; HEAD never streams a whole untrusted directory."""
    container_id, path = source.split(":", 1)
    if len(container_id) != 64 or any(c not in "0123456789abcdef" for c in container_id):
        raise ValueError("A verified full container ID is required")
    if path not in {"/workspace", "/workspace/solution.cpp"}:
        raise ValueError("Only the selected workspace path may be exported")
    profile = Path(prefix[prefix.index("--root") + 1]).parent
    host = json.loads((profile.parent / "recovery-runtime.json").read_text())["docker_host"]
    if not host.startswith("unix://"):
        raise ValueError("Workspace export requires the qualified local Unix API")
    connection = UnixHTTPConnection(host[len("unix://") :])
    try:
        connection.request(
            "HEAD" if header_only else "GET",
            "/v1.40/containers/" + container_id + "/archive?" + urlencode({"path": path}),
        )
        response = connection.getresponse()
        if response.status == 404:
            raise FileNotFoundError("Selected workspace path is absent")
        if response.status != 200:
            raise RuntimeError("Private container archive API failed")
        metadata = json.loads(base64.b64decode(response.getheader("X-Docker-Container-Path-Stat")))
        if header_only:
            evidence = profile / "transfer-stats"
            evidence.mkdir(exist_ok=True, mode=0o700)
            save(
                evidence / (container_id + ".json"),
                {"at": time.time(), "path": path, "stat": metadata},
            )
            return path_header(metadata, path)
        if metadata["size"] > MAX_SOURCE:
            raise ValueError("Selected source exceeds the official source-size bound")
        data = response.read(MAX_SOURCE + 64 * 1024 + 1)
        if len(data) > MAX_SOURCE + 64 * 1024:
            raise ValueError("Workspace archive exceeds transfer bound")
        return data
    finally:
        connection.close()


def selected_file(data):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        items = tar.getmembers()
        if len(items) != 1:
            raise ValueError("Expected exactly one selected file")
        item = items[0]
        if (
            strip_prefix(item.name, "./") != "solution.cpp"
            or not item.isfile()
            or item.size > MAX_SOURCE
        ):
            raise ValueError("Selected source must be a bounded regular solution.cpp")
        stream = tar.extractfile(item)
        content = stream.read(MAX_SOURCE + 1)
        if len(content) != item.size or len(content) > MAX_SOURCE:
            raise ValueError("Selected source archive is incomplete")
        content.decode("utf-8")
        return content


def workspace_directory(data):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
        first = tar.next()
        return (
            first is not None
            and first.isdir()
            and strip_prefix(first.name.rstrip("/").lstrip("/"), "./") == "workspace"
        )


def snapshot_input(workspace):
    marker = workspace / ".apollo-input.json"
    if marker.exists():
        return json.loads(marker.read_text())
    path = workspace / "solution.cpp"
    record = {"present": False}
    if path.exists() or path.is_symlink():
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SOURCE:
                raise ValueError("Prior source is not a bounded regular file")
            with os.fdopen(os.dup(descriptor), "rb") as stream:
                content = stream.read(MAX_SOURCE + 1)
            if len(content) != info.st_size or len(content) > MAX_SOURCE:
                raise ValueError("Prior source changed during transfer")
            content.decode("utf-8")
        finally:
            os.close(descriptor)
        prior = workspace / ".apollo-input.cpp"
        prior.write_bytes(content)
        prior.chmod(0o600)
        record = {"present": True, "sha256": digest(content), "bytes": len(content)}
    save(marker, record)
    return record


def container_info(prefix, selector, expected_image):
    result = subprocess.run(
        [*prefix, "container", "inspect", selector],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    result.check_returncode()
    (info,) = json.loads(result.stdout)
    if strip_prefix(info["Image"], "sha256:") != strip_prefix(expected_image, "sha256:"):
        raise ValueError("MCP container differs from the frozen Apollo sandbox image")
    return info


def execute(prefix, arguments, profile, resolved, config):
    workspace = resolved["workspace"]
    selector = exec_container(arguments)
    if selector is None:
        raise ValueError("Unsupported scoped exec arguments")
    receipt = workspace / ".apollo-solution-export.json"

    def record(value):
        save(receipt, value)
        # Keep transport evidence after the selected host workspace is removed.
        # An optional audit-write failure must not discard a valid exported file.
        with contextlib.suppress(OSError):
            history = profile / "transfer-receipts" / resolved["cell_id"]
            history.mkdir(parents=True, exist_ok=True, mode=0o700)
            save(history / (workspace.name + ".json"), value)

    with (workspace / ".apollo-transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = snapshot_input(workspace)
        before = {"at": time.time(), "cell_id": resolved["cell_id"], "status": "pending"}
        try:
            info = container_info(prefix, selector, config["image_id"])
            container_id = info["Id"]
            before["container_id"] = container_id
            initialized = workspace / (".apollo-container-" + container_id + ".json")
            if not initialized.exists():
                # Existing live sandboxes retain their state. Only newly created
                # sandboxes receive the frozen prior program before first use.
                created = info["Created"]
                if "." in created:
                    import re

                    created = re.sub(r"\.(\d{6})\d+", r".\1", created)
                epoch = datetime.fromisoformat(created.replace("Z", "+00:00")).timestamp()
                if prior["present"] and epoch >= config["enabled_at"]:
                    if workspace_directory(
                        archive(prefix, container_id + ":/workspace", header_only=True)
                    ):
                        try:
                            selected_file(
                                archive(prefix, container_id + ":/workspace/solution.cpp")
                            )
                        except FileNotFoundError:
                            subprocess.run(
                                [
                                    *prefix,
                                    "cp",
                                    str(workspace / ".apollo-input.cpp"),
                                    container_id + ":/workspace/solution.cpp",
                                ],
                                stdin=subprocess.DEVNULL,
                                capture_output=True,
                                check=True,
                                timeout=15,
                            )
                save(initialized, {"at": time.time(), "prior": prior})
        except Exception as exc:
            before["preparation_error"] = type(exc).__name__
        record(before)
        # Fail closed if a timed-out/failed transfer would otherwise leave an
        # older cached program in the host collector's selected output path.
        target = workspace / "solution.cpp"
        target.unlink(missing_ok=True)
        child = subprocess.Popen([*prefix, *arguments], close_fds=False)

        def forward(sig, _frame):
            if child.poll() is None:
                child.send_signal(sig)

        old_handlers = {sig: signal.signal(sig, forward) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            code = child.wait()
            before["original_exit_code"] = code
            if "container_id" not in before:
                raise RuntimeError("MCP container identity was not verified")
            if not workspace_directory(
                archive(prefix, container_id + ":/workspace", header_only=True)
            ):
                raise ValueError("Apollo workspace is not a real directory")
            content = selected_file(archive(prefix, container_id + ":/workspace/solution.cpp"))
            temporary = workspace / (".apollo-source-" + uuid4().hex)
            temporary.write_bytes(content)
            temporary.chmod(0o600)
            temporary.replace(target)
            record(
                {
                    **before,
                    "status": "exported",
                    "sha256": digest(content),
                    "bytes": len(content),
                    "completed_at": time.time(),
                },
            )
        except FileNotFoundError:
            record({**before, "status": "missing", "completed_at": time.time()})
        except Exception as exc:
            record(
                {
                    **before,
                    "status": "error",
                    "error": type(exc).__name__,
                    "reason": str(exc),
                    "completed_at": time.time(),
                },
            )
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
        return code if code >= 0 else 128 - code

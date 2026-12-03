"""Linux namespace boundary and a loopback-to-Unix relay for native Codex.

The relay runs inside the network namespace. It can reach only the mounted
Unix broker socket, never the host's network. This file is also a standalone,
stdlib-only bootstrap executed read-only by the system Python inside Bubblewrap.
"""

from __future__ import annotations

import json
import os
import selectors
import socket
import socketserver
import subprocess
import sys
import threading
from pathlib import Path


def linux_command(
    *, bwrap, codex, package, node, inputs, output, home, temporary, broker, settings
):
    command = [
        str(bwrap),
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for path in (
        "/usr",
        "/bin",
        "/sbin",
        "/lib",
        "/lib64",
        "/etc/ssl",
        "/etc/passwd",
        "/etc/group",
        "/etc/nsswitch.conf",
        "/etc/hosts",
        "/etc/codex",
    ):
        if Path(path).exists():
            command += ["--ro-bind", path, path]
    for source, target in (
        (package, package),
        (node, Path("/runtime/bin/node")),
        (Path(__file__).resolve(), Path("/runtime/codex_linux.py")),
        (inputs, inputs),
        (broker, Path("/broker/gateway.sock")),
    ):
        command += ["--ro-bind", str(source), str(target)]
    for path in (output, home, temporary):
        command += ["--bind", str(path), str(path)]
    command += [
        "--chdir",
        str(output),
        "--",
        "/usr/bin/python3",
        "-I",
        "/runtime/codex_linux.py",
        str(codex),
        json.dumps(settings),
    ]
    return command


def relay_handler(broker):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self):
            # Raw HTTP is forwarded to the single trusted broker, which owns
            # authentication, request validation, bounds and shared accounting.
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as upstream:
                upstream.settimeout(300)
                upstream.connect(str(broker))
                self.request.settimeout(300)
                with selectors.DefaultSelector() as selector:
                    selector.register(self.request, selectors.EVENT_READ, upstream)
                    selector.register(upstream, selectors.EVENT_READ, self.request)
                    while True:
                        events = selector.select(timeout=300)
                        if not events:
                            return
                        for key, _ in events:
                            data = key.fileobj.recv(65536)
                            if not data:
                                return
                            key.data.sendall(data)

    return Handler


def main():
    codex, settings = sys.argv[1], json.loads(sys.argv[2])
    with socketserver.ThreadingTCPServer(
        ("127.0.0.1", 0), relay_handler("/broker/gateway.sock")
    ) as relay:
        relay.daemon_threads = True
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        settings["model_providers.hebe_local.base_url"] = (
            f"http://127.0.0.1:{relay.server_address[1]}"
        )
        command = [codex, "app-server"]
        for key, value in settings.items():
            command += ["-c", f"{key}={json.dumps(value)}"]
        try:
            # Inherit only the already-sanitized environment and JSON-RPC FDs.
            return subprocess.call(command, env=dict(os.environ))
        finally:
            relay.shutdown()
            thread.join(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())

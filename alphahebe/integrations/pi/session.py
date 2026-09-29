"""Run the real Pi agent loop over a private JSON-lines tool bridge.

The SDK is trusted runtime code, not an OS sandbox. The optimizer receives only
explicit controller tools: no builtin shell, filesystem, extensions, or ambient
project discovery. Tool handlers must themselves enforce their side-effect and
execution-time boundaries; Python callbacks cannot be safely force-cancelled.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import queue
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from alphahebe.optimizer.contracts import OptimizerSessionResult, OptimizerTool
from alphahebe.skills import SkillBundle

_PACKAGE = "@earendil-works/pi-coding-agent"
_VERSION = "0.85.1"
_MODULE_DIR = Path(__file__).parent
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_RESERVED_TOOLS = {"read", "bash", "edit", "write", "grep", "find", "ls", "powershell"}


class PiSessionError(RuntimeError):
    """A failed session is not a successful optimization result."""


@dataclass(frozen=True)
class PiOptimizerConfig:
    provider: str
    model: str
    node: str = "node"
    sdk_path: Path | None = None
    api_key_env: str | None = None
    codex_auth_file: Path | None = None
    base_url: str | None = None
    api: str = "openai-completions"
    thinking_level: str = "off"
    timeout_seconds: float = 600
    context_window: int | None = None
    max_tokens: int | None = None
    isolate_process_group: bool = True

    def __post_init__(self) -> None:
        if type(self.isolate_process_group) is not bool:
            raise ValueError("isolate_process_group must be a boolean")
        if not self.provider.strip() or not self.model.strip():
            raise ValueError("Pi provider and model must be explicit and non-empty")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if self.thinking_level not in {"off", "minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("Unsupported Pi thinking_level")
        if self.api_key_env and not self.api_key_env.isidentifier():
            raise ValueError("api_key_env must be an environment variable name")
        if bool(self.api_key_env) == bool(self.codex_auth_file):
            raise ValueError("Specify exactly one of api_key_env or codex_auth_file")
        if self.codex_auth_file and (self.provider != "openai-codex" or self.base_url):
            raise ValueError("codex_auth_file requires the builtin openai-codex provider")
        if self.base_url:
            url = urlsplit(self.base_url)
            if url.scheme not in {"http", "https"} or not url.netloc or url.username:
                raise ValueError("base_url must be an HTTP(S) endpoint without credentials")
            if url.query or url.fragment:
                raise ValueError("base_url must not contain query credentials or fragments")
            if self.api not in {"openai-completions", "openai-responses", "anthropic-messages"}:
                raise ValueError("Unsupported custom provider API")
        if not self.base_url and (self.context_window is not None or self.max_tokens is not None):
            raise ValueError(
                "max_tokens/context_window overrides require a custom compatible endpoint; "
                "builtin Pi providers do not expose a uniform output-limit contract"
            )
        context_window = self.context_window if self.context_window is not None else 128000
        max_tokens = self.max_tokens if self.max_tokens is not None else 16384
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (context_window, max_tokens)
            )
            or not 0 < max_tokens <= context_window
        ):
            raise ValueError("Require integer 0 < max_tokens <= context_window")


class PiOptimizerSession:
    """A fresh Pi session per call, with persisted history owned by the caller."""

    def __init__(self, config: PiOptimizerConfig):
        self.config = config

    def preflight(self) -> dict[str, Any]:
        """Validate local runtime and authorized credentials without a model call.

        Credentials are checked for this session's deadline and never returned.
        This does not claim endpoint availability or model entitlement.
        """
        self._sdk_path()
        self._node_path()
        self._credential()
        return self.identity

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "backend": "pi-sdk",
            "package": _PACKAGE,
            "version": _VERSION,
            "bridge_sha256": hashlib.sha256((_MODULE_DIR / "bridge.mjs").read_bytes()).hexdigest(),
            "auth_bridge_sha256": hashlib.sha256(
                (_MODULE_DIR / "auth.mjs").read_bytes()
            ).hexdigest(),
            "runtime_lock_sha256": hashlib.sha256(
                (_MODULE_DIR / "pnpm-lock.yaml").read_bytes()
            ).hexdigest(),
            "provider": self.config.provider,
            "model": self.config.model,
            "thinking_level": self.config.thinking_level,
            "timeout_seconds": self.config.timeout_seconds,
            "isolate_process_group": self.config.isolate_process_group,
            "base_url": self.config.base_url,
            "api": self.config.api if self.config.base_url else "builtin",
            "context_window": (self.config.context_window or 128000)
            if self.config.base_url
            else None,
            "max_tokens": (self.config.max_tokens or 16384) if self.config.base_url else None,
        }

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        skills: Sequence[SkillBundle],
        tools: Sequence[OptimizerTool],
        on_event: Callable[[dict], None] | None = None,
    ) -> OptimizerSessionResult:
        if not prompt.strip() or not system_prompt.strip():
            raise ValueError("Pi prompt and system_prompt must be non-empty")
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names) or any(not _NAME.fullmatch(name) for name in names):
            raise ValueError("Tool names must be unique valid identifiers")
        if _RESERVED_TOOLS.intersection(names):
            raise ValueError("Builtin Pi tool names are not permitted")
        if len({skill.name for skill in skills}) != len(skills):
            raise ValueError("Skill names must be unique")
        for skill in skills:
            if hashlib.sha256(skill.instructions.encode()).hexdigest() != skill.sha256:
                raise ValueError(f"Skill digest mismatch: {skill.name}")
        sdk = self._sdk_path()
        node = self._node_path()
        credential = self._credential()
        events: list[dict] = []

        def record(event: dict) -> None:
            safe = _redact(event, credential)
            events.append(safe)
            if on_event:
                on_event(safe)

        with tempfile.TemporaryDirectory(prefix="alphahebe-pi-") as workspace:
            environment = {
                "PATH": str(Path(node).parent) + os.pathsep + os.defpath,
                "HOME": workspace,
                "TMPDIR": workspace,
                "HEBE_PI_API_KEY": credential,
                "PI_CODING_AGENT_DIR": workspace,
            }
            payload = {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "skills": [vars(skill) for skill in skills],
                "tools": [
                    {"name": t.name, "description": t.description, "parameters": t.parameters}
                    for t in tools
                ],
                "provider": self.config.provider,
                "codex_access_token": self.config.codex_auth_file is not None,
                "model": self.config.model,
                "thinking_level": self.config.thinking_level,
                "base_url": self.config.base_url,
                "api": self.config.api,
                "context_window": self.identity["context_window"],
                "max_tokens": self.identity["max_tokens"],
                "sdk_path": str(sdk),
                "workspace": workspace,
            }
            record({"type": "session_requested", "identity": self.identity})
            with tempfile.TemporaryFile() as errors:
                process = subprocess.Popen(
                    [node, str(_MODULE_DIR / "bridge.mjs")],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=errors,
                    cwd=workspace,
                    env=environment,
                    start_new_session=self.config.isolate_process_group,
                )
                try:
                    return self._exchange(process, payload, tools, events, record)
                except (PiSessionError, TimeoutError):
                    raise
                except Exception as exc:
                    # Controller exceptions must not be converted to agent-visible
                    # success or copied to logs with possibly sensitive details.
                    record({"type": "session_failed", "error_type": type(exc).__name__})
                    raise PiSessionError(f"Pi bridge failed ({type(exc).__name__})") from None
                finally:
                    if process.poll() is None:
                        if self.config.isolate_process_group:
                            os.killpg(process.pid, signal.SIGKILL)
                        else:
                            # Nested target sessions belong to the evaluator's
                            # group. Its owner kills descendants on hard timeout;
                            # this child must never kill that evaluator group.
                            process.kill()
                    process.wait()
                    if process.stdin:
                        process.stdin.close()
                    if process.stdout:
                        process.stdout.close()

    def _node_path(self) -> str:
        node = shutil.which(self.config.node)
        if node is None:
            raise PiSessionError("Node.js is unavailable; configure the node executable")
        try:
            probe = subprocess.run(
                [node, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
                env={"PATH": os.defpath},
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise PiSessionError("Could not validate Node.js runtime version") from exc
        match = re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", probe.stdout.strip())
        if match is None or tuple(map(int, match.groups())) < (22, 19, 0):
            raise PiSessionError("Pinned Pi SDK requires Node.js >=22.19.0")
        return node

    def _sdk_path(self) -> Path:
        path = self.config.sdk_path or _MODULE_DIR / "node_modules" / _PACKAGE
        path = Path(path).resolve()
        try:
            manifest = json.loads((path / "package.json").read_text())
        except (OSError, ValueError):
            raise PiSessionError(
                "Pi SDK is not installed; install the pinned runtime package"
            ) from None
        if manifest.get("name") != _PACKAGE or manifest.get("version") != _VERSION:
            raise PiSessionError(f"Pi SDK must be exactly {_PACKAGE}@{_VERSION}")
        return path

    def _credential(self) -> str:
        if self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env, "")
            if not key:
                raise PiSessionError(f"Missing credential environment: {self.config.api_key_env}")
            return key
        try:
            auth = json.loads(Path(self.config.codex_auth_file).read_text())
            token = auth["tokens"]["access_token"]
            claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "==="))
            expires = float(claims["exp"])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            raise PiSessionError(
                "Cannot read a valid Codex access token from codex_auth_file"
            ) from None
        if expires <= time.time() + self.config.timeout_seconds + 300:
            raise PiSessionError(
                "Codex access token expires before the session deadline; refresh login"
            )
        return token

    def _exchange(self, process, payload, tools, events, record) -> OptimizerSessionResult:
        deadline = time.monotonic() + self.config.timeout_seconds
        messages: queue.Queue = queue.Queue()

        def read_messages() -> None:
            for line in iter(process.stdout.readline, b""):
                messages.put(line)
            messages.put(None)

        threading.Thread(target=read_messages, daemon=True).start()

        def send(message: Mapping) -> None:
            process.stdin.write((json.dumps(message, allow_nan=False) + "\n").encode())
            process.stdin.flush()

        send(payload)
        handlers = {tool.name: tool.handler for tool in tools}
        calls: set[str] = set()
        started = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                record({"type": "session_failed", "error_type": "timeout"})
                raise TimeoutError("Pi optimizer session exceeded its deadline")
            try:
                line = messages.get(timeout=remaining)
            except queue.Empty:
                record({"type": "session_failed", "error_type": "timeout"})
                raise TimeoutError("Pi optimizer session exceeded its deadline") from None
            if line is None:
                raise PiSessionError("Pi bridge exited without a completed result")
            event = json.loads(line)
            kind = event.get("type")
            if kind == "session_started":
                if started or sorted(event.get("tools", [])) != sorted(handlers):
                    raise PiSessionError("Pi active tool set differs from the controller allowlist")
                started = True
            if kind == "tool_call":
                call_id, name, arguments = (
                    event.get("id"),
                    event.get("name"),
                    event.get("arguments"),
                )
                if not started or not isinstance(call_id, str) or call_id in calls:
                    raise PiSessionError("Invalid or duplicate Pi tool call")
                if name not in handlers or not isinstance(arguments, dict):
                    raise PiSessionError("Pi requested an unauthorized or malformed tool")
                calls.add(call_id)
                record(event)
                result = handlers[name](arguments)
                if not isinstance(result, dict):
                    raise PiSessionError("Controller tool result must be a dictionary")
                record({"type": "tool_result", "id": call_id, "name": name, "result": result})
                send({"type": "tool_result", "id": call_id, "result": result})
                continue
            record(event)
            if kind == "error":
                raise PiSessionError("Pi model session failed; inspect the recorded error event")
            if kind == "result":
                if not started:
                    raise PiSessionError("Pi returned a result before session initialization")
                process.stdin.close()
                process.wait(timeout=max(0.01, deadline - time.monotonic()))
                if process.returncode:
                    raise PiSessionError("Pi bridge failed after producing its result")
                return OptimizerSessionResult(
                    text=events[-1]["text"],
                    usage=events[-1]["usage"],
                    events=tuple(events),
                    identity={
                        **self.identity,
                        "skills": [
                            {"name": s["name"], "sha256": s["sha256"]} for s in payload["skills"]
                        ],
                        "tools": list(handlers),
                    },
                )


def _redact(value: Any, credential: str) -> Any:
    """Never persist a credential echoed in a provider or controller error."""
    if isinstance(value, str):
        return value.replace(credential, "[REDACTED]")
    if isinstance(value, dict):
        return {key: _redact(item, credential) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item, credential) for item in value]
    return value

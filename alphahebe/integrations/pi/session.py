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

from alphahebe._internal import deterministic_json
from alphahebe.optimization.lifecycle.contracts.session import (
    OptimizerSessionInterrupted,
    OptimizerSessionResult,
    OptimizerTool,
)
from alphahebe.optimization.skills import SkillBundle

from .checkpoint import checkpoint_usage, same_json, session_checkpoint

_PACKAGE = "@earendil-works/pi-coding-agent"
_VERSION = "1.5.0"
_MODULE_DIR = Path(__file__).parent
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_RESERVED_TOOLS = {"read", "bash", "edit", "write", "grep", "find", "ls", "powershell"}


def _tool_contract(tool: OptimizerTool) -> dict[str, Any]:
    contract = {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    }
    if tool.strict_arguments:
        contract["strict_arguments"] = True
    return contract


def _bridge_message_json(payload: Mapping) -> str:
    entries = payload.get("pi_entries")
    if not entries:
        return deterministic_json.dumps(payload)

    # Checkpoints sort object keys, but Pi renders prompt sections in insertion
    # order. Restore the two validated sections at the SDK boundary.
    restored = []
    ordered_sections = []
    for entry in entries:
        field = "message" if entry["type"] == "message" else "systemMessage"
        message = entry.get(field)
        if isinstance(message, dict) and message.get("role") == "system":
            sections = message["sections"]
            ordered = {"preamble": sections["preamble"], "cwd": sections["cwd"]}
            ordered_sections.append(ordered)
            entry = {**entry, field: {**message, "sections": ordered}}
        restored.append(entry)
    return deterministic_json.dumps(
        {**payload, "pi_entries": restored}, preserve_key_order_for=ordered_sections
    )


class PiSessionError(RuntimeError):
    """A failed session is not a successful optimization result."""


class PiSessionInterrupted(PiSessionError, OptimizerSessionInterrupted):
    """The runtime stopped transiently; durable callers may resume its snapshot."""


class PiModelOutputRejected(PiSessionError):
    """The model exhausted an explicit budget or failed to submit complete output."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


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
    timeout_seconds: float | None = 600
    context_window: int | None = None
    max_tokens: int | None = None
    isolate_process_group: bool = True
    request_timeout_seconds: float | None = 300
    auto_compaction: bool = False
    max_request_bytes: int | None = None
    compaction_keep_recent_tokens: int = 20000
    http_proxy: str | None = None
    require_tool_call: bool = False
    temperature: float | None = None
    top_p: float | None = None
    generation_seed: int | None = None
    thinking_token_budget: int | None = None
    compaction_reserve_tokens: int | None = None
    max_model_calls: int | None = None
    verify_context_tokens: bool = False
    output_budget: str = "fixed"
    thinking_format: str | None = None
    thinking_level_map: dict | None = None
    max_transient_retries: int = 0

    top_k: int | None = None
    sdk_version: str = _VERSION
    sdk_lock_path: Path | None = None

    def __post_init__(self) -> None:
        if self.sdk_version != _VERSION:
            raise ValueError(f"Pi SDK must be exactly {_PACKAGE}@{_VERSION}")
        if self.top_k is not None and (
            type(self.top_k) is not int
            or not 1 <= self.top_k <= 1000
            or not self.base_url
            or self.api != "openai-completions"
        ):
            raise ValueError("top_k requires a custom chat endpoint and integer in [1, 1000]")
        if self.output_budget not in {"fixed", "remaining_context"}:
            raise ValueError("Unsupported output_budget")
        if self.output_budget == "remaining_context" and (
            not self.verify_context_tokens
            or self.max_tokens is not None
            or self.context_window is None
        ):
            raise ValueError(
                "remaining_context requires token verification and forbids fixed max_tokens"
            )
        if self.thinking_format not in {None, "chat-template"}:
            raise ValueError("Unsupported thinking_format")
        if self.thinking_format and (not self.base_url or self.api != "openai-completions"):
            raise ValueError("chat-template thinking requires a custom chat endpoint")
        if self.thinking_level_map is not None and (
            not isinstance(self.thinking_level_map, dict)
            or not self.base_url
            or any(
                key not in {"off", "minimal", "low", "medium", "high", "xhigh"}
                or value is not None
                and (not isinstance(value, str) or not value)
                for key, value in self.thinking_level_map.items()
            )
        ):
            raise ValueError("Invalid custom thinking_level_map")
        if type(self.max_transient_retries) is not int or not 0 <= self.max_transient_retries <= 10:
            raise ValueError("Invalid max_transient_retries")
        if type(self.verify_context_tokens) is not bool or (
            self.verify_context_tokens and (not self.base_url or self.api != "openai-completions")
        ):
            raise ValueError("verify_context_tokens requires a custom chat endpoint")
        if type(self.require_tool_call) is not bool:
            raise ValueError("require_tool_call must be a boolean")
        if type(self.auto_compaction) is not bool:
            raise ValueError("auto_compaction must be a boolean")
        if (
            type(self.compaction_keep_recent_tokens) is not int
            or self.compaction_keep_recent_tokens <= 0
        ):
            raise ValueError("compaction_keep_recent_tokens must be a positive integer")
        if self.max_request_bytes is not None and (
            type(self.max_request_bytes) is not int or self.max_request_bytes <= 0
        ):
            raise ValueError("max_request_bytes must be a positive integer or None")
        if self.max_request_bytes is not None and not self.auto_compaction:
            raise ValueError("max_request_bytes requires auto_compaction")
        if type(self.isolate_process_group) is not bool:
            raise ValueError("isolate_process_group must be a boolean")
        if not self.provider.strip() or not self.model.strip():
            raise ValueError("Pi provider and model must be explicit and non-empty")
        for name, value in (
            ("timeout_seconds", self.timeout_seconds),
            ("request_timeout_seconds", self.request_timeout_seconds),
        ):
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            self.request_timeout_seconds is not None
            and self.request_timeout_seconds * 1000 > 2147483647
        ):
            raise ValueError("request_timeout_seconds exceeds the pinned SDK timer limit")
        if self.request_timeout_seconds is None and (
            not self.base_url or self.api != "openai-completions"
        ):
            raise ValueError("Unbounded provider requests require a custom OpenAI chat endpoint")
        for name in ("thinking_token_budget", "compaction_reserve_tokens", "max_model_calls"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer or None")
        if self.thinking_token_budget is not None and (
            not self.base_url
            or self.api != "openai-completions"
            or self.thinking_level == "off"
            or self.max_tokens is None
            or self.thinking_token_budget >= self.max_tokens
        ):
            raise ValueError(
                "thinking_token_budget requires a custom chat-template endpoint, "
                "thinking and larger max_tokens"
            )
        if self.compaction_reserve_tokens is not None and (
            not self.auto_compaction
            or self.context_window is None
            or self.compaction_reserve_tokens >= self.context_window
            or self.compaction_keep_recent_tokens
            >= self.context_window - self.compaction_reserve_tokens
        ):
            raise ValueError(
                "compaction_reserve_tokens requires auto_compaction and room for recent context"
            )
        for name, value, lower, upper in (
            ("temperature", self.temperature, 0, 2),
            ("top_p", self.top_p, 0, 1),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < lower
                or value > upper
                or (name == "top_p" and value == 0)
            ):
                raise ValueError(f"{name} must be finite and within its sampling range")
        if self.generation_seed is not None and (
            type(self.generation_seed) is not int or not 0 <= self.generation_seed <= 2**53 - 1
        ):
            # The bridge passes JSON through JavaScript; larger integers lose identity.
            raise ValueError("generation_seed must be a nonnegative safe JSON integer")
        if any(
            value is not None for value in (self.temperature, self.top_p, self.generation_seed)
        ) and (not self.base_url or self.api not in {"openai-completions", "openai-responses"}):
            raise ValueError(
                "Sampling overrides require a custom OpenAI-compatible endpoint; "
                "builtin providers do not expose a uniform sampling contract"
            )
        if self.thinking_level not in {"off", "minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("Unsupported Pi thinking_level")
        if self.api_key_env and not self.api_key_env.isidentifier():
            raise ValueError("api_key_env must be an environment variable name")
        if bool(self.api_key_env) == bool(self.codex_auth_file):
            raise ValueError("Specify exactly one of api_key_env or codex_auth_file")
        if self.codex_auth_file and (self.provider != "openai-codex" or self.base_url):
            raise ValueError("codex_auth_file requires the builtin openai-codex provider")
        if not self.base_url and self.api != "openai-completions":
            raise ValueError(
                "api overrides require a custom base_url; "
                "builtin providers use their registered API"
            )
        if self.http_proxy is not None:
            if not isinstance(self.http_proxy, str) or not self.http_proxy.strip():
                raise ValueError("http_proxy must be a nonempty HTTP(S) proxy URL")
            proxy = urlsplit(self.http_proxy)
            if (
                proxy.scheme not in {"http", "https"}
                or not proxy.hostname
                or proxy.username is not None
                or proxy.password is not None
                or proxy.query
                or proxy.fragment
                or proxy.path not in {"", "/"}
            ):
                raise ValueError("http_proxy must be an HTTP(S) origin without credentials")
            try:
                _ = proxy.port  # urlsplit validates port syntax/range lazily.
            except ValueError:
                raise ValueError("http_proxy has an invalid port") from None
        if self.base_url:
            url = urlsplit(self.base_url)
            if (
                url.scheme not in {"http", "https"}
                or not url.netloc
                or url.username is not None
                or url.password is not None
            ):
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
            "version": self.config.sdk_version,
            "bridge_sha256": hashlib.sha256((_MODULE_DIR / "bridge.mjs").read_bytes()).hexdigest(),
            "auth_bridge_sha256": hashlib.sha256(
                (_MODULE_DIR / "auth.mjs").read_bytes()
            ).hexdigest(),
            "model_runtime_sha256": hashlib.sha256(
                (_MODULE_DIR / "model_runtime.mjs").read_bytes()
            ).hexdigest(),
            "codex_stream_sha256": hashlib.sha256(
                (_MODULE_DIR / "codex_stream.mjs").read_bytes()
            ).hexdigest(),
            "runtime_lock_sha256": hashlib.sha256(
                Path(self.config.sdk_lock_path or _MODULE_DIR / "pnpm-lock.yaml").read_bytes()
            ).hexdigest(),
            "provider": self.config.provider,
            "model": self.config.model,
            "http_proxy": self.config.http_proxy,
            "require_tool_call": self.config.require_tool_call,
            "thinking_level": self.config.thinking_level,
            "timeout_seconds": self.config.timeout_seconds,
            "request_timeout_seconds": self.config.request_timeout_seconds,
            "auto_compaction": self.config.auto_compaction,
            "max_request_bytes": self.config.max_request_bytes,
            "compaction_keep_recent_tokens": self.config.compaction_keep_recent_tokens,
            "isolate_process_group": self.config.isolate_process_group,
            "base_url": self.config.base_url,
            "api": self.config.api if self.config.base_url else "builtin",
            "context_window": (self.config.context_window or 128000)
            if self.config.base_url
            else None,
            "max_tokens": (
                (
                    self.config.context_window
                    if self.config.output_budget == "remaining_context"
                    else self.config.max_tokens
                )
                or 16384
            )
            if self.config.base_url
            else None,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            **({"top_k": self.config.top_k} if self.config.top_k is not None else {}),
            "generation_seed": self.config.generation_seed,
            "thinking_token_budget": self.config.thinking_token_budget,
            "compaction_reserve_tokens": self.config.compaction_reserve_tokens,
            "max_model_calls": self.config.max_model_calls,
            "verify_context_tokens": self.config.verify_context_tokens,
            "output_budget": self.config.output_budget,
            "thinking_format": self.config.thinking_format,
            "thinking_level_map": self.config.thinking_level_map,
            "max_transient_retries": self.config.max_transient_retries,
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
        return self._run(
            prompt, system_prompt=system_prompt, skills=skills, tools=tools, on_event=on_event
        )

    def run_durable(
        self,
        prompt: str,
        *,
        system_prompt: str,
        skills: Sequence[SkillBundle],
        tools: Sequence[OptimizerTool],
        on_checkpoint: Callable[[dict], None],
        checkpoint: dict | None = None,
        on_event: Callable[[dict], None] | None = None,
        follow_up: str | None = None,
        model_call_limit: int | None = None,
        deadline: float | None = None,
    ) -> OptimizerSessionResult:
        """Resume finalized context and receipts; the caller durably stores snapshots.

        The callback is a synchronous persistence barrier. A tool whose result is
        missing can run again, so its controller must reconcile its own durable
        receipt before repeating side effects. No exactly-once execution is claimed.
        ``controller_cursor`` is opaque metadata owned by that controller.
        ``follow_up`` continues the same saved context, including a completed
        session. Invocation limits/deadlines can only tighten the configured
        budget; dispatch reservations remain cumulative across continuations.
        """
        if not callable(on_checkpoint):
            raise ValueError("run_durable requires a synchronous on_checkpoint callback")
        return self._run(
            prompt,
            system_prompt=system_prompt,
            skills=skills,
            tools=tools,
            on_event=on_event,
            checkpoint=checkpoint,
            on_checkpoint=on_checkpoint,
            follow_up=follow_up,
            model_call_limit=model_call_limit,
            deadline=deadline,
        )

    def _run(
        self,
        prompt,
        *,
        system_prompt,
        skills,
        tools,
        on_event,
        checkpoint=None,
        on_checkpoint=None,
        follow_up=None,
        model_call_limit=None,
        deadline=None,
    ) -> OptimizerSessionResult:
        if follow_up is not None and (
            checkpoint is None or not isinstance(follow_up, str) or not follow_up.strip()
        ):
            raise ValueError("follow_up requires a saved checkpoint and nonempty text")
        if model_call_limit is not None and (
            self.config.max_model_calls is None
            or type(model_call_limit) is not int
            or not 0 < model_call_limit <= self.config.max_model_calls
        ):
            raise ValueError("model_call_limit must tighten the configured model-call budget")
        if deadline is not None and (
            type(deadline) not in (int, float) or not math.isfinite(deadline)
        ):
            raise ValueError("deadline must be a finite monotonic timestamp")
        if on_checkpoint is not None and self.config.require_tool_call:
            raise ValueError("require_tool_call is unavailable for durable sessions")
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
        events: list[dict] = []
        state = None
        if on_checkpoint is not None:
            binding = {
                "identity": self.identity,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "system_prompt_sha256": hashlib.sha256(system_prompt.encode()).hexdigest(),
                "skills": [{"name": s.name, "sha256": s.sha256} for s in skills],
                "tools": [_tool_contract(t) for t in tools],
            }
            preamble = "\n".join(
                [
                    system_prompt,
                    *[
                        f"\n<alphahebe-skill name={deterministic_json.dumps(s.name)} "
                        f'sha256="{s.sha256}">\n'
                        f"{s.instructions}\n</alphahebe-skill>"
                        for s in skills
                    ],
                ]
            )
            binding["sdk_preamble_sha256"] = hashlib.sha256(preamble.encode()).hexdigest()
            state = session_checkpoint(checkpoint, binding)
            if state["phase"] == "completed" and follow_up is None:
                result = state["result"]
                event = {"type": "result", **result, "restored": True}
                if on_event:
                    on_event(event)
                return OptimizerSessionResult(
                    text=result["text"],
                    usage=result["usage"],
                    events=(event,),
                    identity={
                        **self.identity,
                        "skills": [{"name": s.name, "sha256": s.sha256} for s in skills],
                        "tools": names,
                    },
                )
            if follow_up is not None:
                state["phase"] = "running"
                state.pop("result", None)
            limit = model_call_limit or self.config.max_model_calls
            if limit is not None and state["provider_dispatches"] >= limit:
                raise PiModelOutputRejected("call_limit")
        node = self._node_path()
        sdk = self._sdk_path()
        credential = self._credential()

        def save() -> None:
            if state is not None:
                snapshot = deterministic_json.normalize(_redact(state, credential))
                on_checkpoint(snapshot)
                # A caller may attach its ledger cursor while saving, but cannot
                # mutate Pi's message/receipt state through the callback argument.
                if "controller_cursor" in snapshot:
                    state["controller_cursor"] = snapshot["controller_cursor"]

        def record(event: dict) -> None:
            safe = _redact(event, credential)
            if state is not None and safe.get("type") == "model_dispatch":
                state["provider_dispatches"] = safe["call"]
                save()  # Reserve durably before ACK permits provider transport.
            if state is not None and safe.get("type") == "context_snapshot":
                state["pi_entries"] = safe["entries"]
                state["pi_entries_message_count"] = len(state["messages"])
                save()
                # The full context belongs in the checkpoint, not duplicated
                # into every event log and in-memory event collection.
                safe = {
                    "type": "context_snapshot",
                    "entry_count": len(safe["entries"]),
                    "sha256": hashlib.sha256(deterministic_json.bytes(safe["entries"])).hexdigest(),
                }
            events.append(safe)
            if state is not None and safe.get("type") == "pi_event":
                inner = safe["event"]
                if inner.get("type") == "message_end":
                    message = inner["message"]
                    if message.get("role") in {"user", "assistant", "toolResult"}:
                        state["messages"].append(message)
                        save()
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
                "tools": [_tool_contract(t) for t in tools],
                "provider": self.config.provider,
                "codex_access_token": self.config.codex_auth_file is not None,
                "model": self.config.model,
                "http_proxy": self.config.http_proxy,
                "require_tool_call": self.config.require_tool_call,
                "thinking_level": self.config.thinking_level,
                "base_url": self.config.base_url,
                "api": self.config.api,
                "context_window": self.identity["context_window"],
                "max_tokens": self.identity["max_tokens"],
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "generation_seed": self.config.generation_seed,
                "sdk_path": str(sdk),
                "sdk_version": self.config.sdk_version,
                "top_k": self.config.top_k,
                "workspace": workspace,
                "durable": state is not None,
                "session_id": state["session_id"] if state is not None else None,
                "rendered_system_prompt_sha256": state.get("rendered_system_prompt_sha256")
                if state is not None
                else None,
                "request_timeout_ms": 0
                if self.config.request_timeout_seconds is None
                else max(1, math.ceil(self.config.request_timeout_seconds * 1000)),
                "messages": state["messages"] if state is not None else [],
                "pi_entries": state.get("pi_entries") if state is not None else None,
                "pi_entries_message_count": state.get("pi_entries_message_count", 0)
                if state is not None
                else 0,
                "auto_compaction": self.config.auto_compaction,
                "max_request_bytes": self.config.max_request_bytes,
                "compaction_keep_recent_tokens": self.config.compaction_keep_recent_tokens,
                "thinking_token_budget": self.config.thinking_token_budget,
                "compaction_reserve_tokens": self.config.compaction_reserve_tokens,
                "max_model_calls": self.config.max_model_calls,
                "model_call_limit": model_call_limit,
                "model_calls_used": state["provider_dispatches"] if state is not None else 0,
                "follow_up": follow_up,
                "verify_context_tokens": self.config.verify_context_tokens,
                "output_budget": self.config.output_budget,
                "thinking_format": self.config.thinking_format,
                "thinking_level_map": self.config.thinking_level_map,
                "max_transient_retries": self.config.max_transient_retries,
            }
            save()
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
                    return self._exchange(
                        process,
                        payload,
                        tools,
                        events,
                        record,
                        state,
                        save,
                        deadline,
                    )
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
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            except PermissionError as exc:
                                # Darwin can report EPERM while an already killed
                                # group leader is exiting. Confirm termination;
                                # never suppress a permission failure for a live child.
                                try:
                                    process.wait(timeout=10)
                                except subprocess.TimeoutExpired:
                                    raise exc from None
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
        version = self.config.sdk_version
        if manifest.get("name") != _PACKAGE or manifest.get("version") != version:
            raise PiSessionError(f"Pi SDK must be exactly {_PACKAGE}@{version}")
        if self.config.sdk_lock_path:
            lock = Path(self.config.sdk_lock_path).resolve()
            key = f"node_modules/{_PACKAGE}"
            if path != (lock.parent / key).resolve():
                raise PiSessionError("Pi SDK and lock must name the same installation")
            try:
                packages = json.loads(lock.read_bytes())["packages"]
                installed = json.loads(
                    (lock.parent / "node_modules/.package-lock.json").read_bytes()
                )["packages"]
                entry = installed[key]
                valid = (
                    entry["version"] == version
                    and entry["integrity"]
                    and all(packages.get(name) == item for name, item in installed.items())
                )
            except (OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
                raise PiSessionError("Cannot verify the external Pi SDK lock") from exc
            if not valid:
                raise PiSessionError("Installed Pi SDK differs from the selected lock")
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
        credential_window = (
            self.config.timeout_seconds or self.config.request_timeout_seconds or 300
        )
        if expires <= time.time() + credential_window + 300:
            raise PiSessionError(
                "Codex access token expires before the session deadline; refresh login"
            )
        return token

    def _exchange(
        self,
        process,
        payload,
        tools,
        events,
        record,
        state=None,
        save=lambda: None,
        controller_deadline=None,
    ) -> OptimizerSessionResult:
        deadline = (
            None
            if self.config.timeout_seconds is None
            else time.monotonic() + self.config.timeout_seconds
        )
        if controller_deadline is not None:
            deadline = (
                controller_deadline if deadline is None else min(deadline, controller_deadline)
            )
        dispatches = payload["model_calls_used"]
        messages: queue.Queue = queue.Queue()

        def remaining_time():
            if deadline is None:
                return None
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                record({"type": "session_failed", "error_type": "timeout"})
                raise TimeoutError("Pi optimizer session exceeded its deadline")
            return remaining

        def read_messages() -> None:
            for line in iter(process.stdout.readline, b""):
                messages.put(line)
            messages.put(None)

        threading.Thread(target=read_messages, daemon=True).start()
        started = False

        def send(message: Mapping) -> None:
            remaining_time()
            try:
                process.stdin.write((_bridge_message_json(message) + "\n").encode())
                process.stdin.flush()
            except BrokenPipeError:
                if started:
                    raise PiSessionInterrupted(
                        "Pi bridge disconnected during its session"
                    ) from None
                raise PiSessionError("Pi bridge disconnected before initialization") from None

        send(payload)
        handlers = {tool.name: tool.handler for tool in tools}
        calls: set[str] = set()
        while True:
            try:
                line = messages.get(timeout=remaining_time())
            except queue.Empty:
                record({"type": "session_failed", "error_type": "timeout"})
                raise TimeoutError("Pi optimizer session exceeded its deadline") from None
            if line is None:
                if started:
                    raise PiSessionInterrupted("Pi bridge exited before completing its session")
                raise PiSessionError("Pi bridge exited without a completed result")
            event = json.loads(line)
            kind = event.get("type")
            if kind == "session_started":
                if started or sorted(event.get("tools", [])) != sorted(handlers):
                    raise PiSessionError("Pi active tool set differs from the controller allowlist")
                started = True
                if state is not None:
                    state["rendered_system_prompt_sha256"] = event["system_prompt_sha256"]
                    save()
            if kind == "model_dispatch":
                if (
                    not started
                    or event.get("call") != dispatches + 1
                    or not isinstance(event.get("id"), str)
                    or any(
                        bound is not None and event["call"] > bound
                        for bound in (self.config.max_model_calls, payload["model_call_limit"])
                    )
                ):
                    raise PiSessionError("Invalid Pi provider dispatch reservation")
                record(event)
                dispatches += 1
                send(
                    {"type": "model_dispatch_ack", "id": event["id"], "result": {"recorded": True}}
                )
                continue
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
                receipt = None
                if state is not None:
                    receipt = next(
                        (item for item in state["tool_receipts"] if item["id"] == call_id), None
                    )
                    if receipt is not None and (
                        receipt["name"] != name or not same_json(receipt["arguments"], arguments)
                    ):
                        raise PiSessionError("Pi tool receipt identity changed")
                    if receipt is None:
                        original = next(
                            call["arguments"]
                            for message in state["messages"]
                            if message["role"] == "assistant"
                            and message.get("stopReason") not in {"error", "aborted", "length"}
                            for call in message["content"]
                            if call.get("type") == "toolCall" and call["id"] == call_id
                        )
                        receipt = {
                            "id": call_id,
                            "name": name,
                            "arguments": deterministic_json.normalize(arguments),
                            "model_arguments": original,
                        }
                        state["tool_receipts"].append(receipt)
                    save()  # Intent is durable before the controller starts.
                result = (
                    receipt["result"]
                    if receipt is not None and "result" in receipt
                    else handlers[name](arguments)
                )
                if not isinstance(result, dict):
                    raise PiSessionError("Controller tool result must be a dictionary")
                result = deterministic_json.normalize(result)
                if receipt is not None:
                    receipt["result"] = result
                    save()  # Result is durable before Pi receives its ACK.
                record({"type": "tool_result", "id": call_id, "name": name, "result": result})
                send({"type": "tool_result", "id": call_id, "result": result})
                continue
            if kind == "result" and state is not None:
                event["usage"] = checkpoint_usage(
                    state["messages"], event["usage"], state.get("pi_entries", [])
                )
                event["usage"]["provider_dispatches"] = state["provider_dispatches"]
            record(event)
            if kind == "error":
                if event.get("rejection_kind") in {
                    "truncated",
                    "no_submission",
                    "call_limit",
                    "context_limit",
                }:
                    raise PiModelOutputRejected(event["rejection_kind"])
                if started and event.get("interrupted") is True:
                    raise PiSessionInterrupted(
                        "Pi model session failed after a transient request interruption"
                    )
                raise PiSessionError("Pi model session failed; inspect the recorded error event")
            if kind == "result":
                if not started:
                    raise PiSessionError("Pi returned a result before session initialization")
                process.stdin.close()
                try:
                    process.wait(timeout=remaining_time())
                except subprocess.TimeoutExpired:
                    record({"type": "session_failed", "error_type": "timeout"})
                    raise TimeoutError("Pi optimizer session exceeded its deadline") from None
                if process.returncode:
                    if process.returncode < 0:
                        raise PiSessionInterrupted(
                            "Pi bridge was killed after producing its result"
                        )
                    raise PiSessionError("Pi bridge failed after producing its result")
                if state is not None:
                    state["phase"] = "completed"
                    state["result"] = {"text": events[-1]["text"], "usage": events[-1]["usage"]}
                    save()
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

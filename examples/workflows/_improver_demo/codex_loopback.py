"""OpenAI-compatible loopback over the locally authenticated Codex CLI account.

Serves ``/v1/chat/completions`` (with tool calling) and ``/v1/models`` by
translating to the ChatGPT Codex ``responses`` endpoint using the tokens in
the operator's ``~/.codex/auth.json``. This is the loopback Codex adapter the
repository docs describe for GPT-5.6 access: no credentials are stored here,
and traffic egresses through the configured proxy. The default reasoning
effort is ``xhigh`` (the terra-xhigh mode), overridable per request via a
``<model>-<effort>`` suffix or the ``reasoning_effort`` field.
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import urllib.error
import urllib.request
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_EFFORT = "xhigh"
EFFORTS = frozenset({"low", "medium", "high", "xhigh"})
DEFAULT_PROXY = "http://127.0.0.1:17890"
UPSTREAM = "https://chatgpt.com/backend-api/codex/responses"
DEFAULT_MODELS = (
    "gpt-5.6-terra",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.5",
    "gpt-5.4",
    "gpt-5.4-mini",
)


def split_model(model: str, default_effort: str = DEFAULT_EFFORT) -> tuple[str, str]:
    if ":" in model:
        model, effort = model.split(":", 1)
        return model, effort
    base, _, suffix = model.rpartition("-")
    if base and suffix in EFFORTS:
        return base, suffix
    return model, default_effort


class _BadRequest(ValueError):
    """A client request shape the loopback refuses instead of mangling."""


def _content_text(content: object) -> str:
    # Chat-completions content is ``string | array``; text parts fold into one
    # string, and anything else is refused rather than shipped upstream as a
    # Python repr of the part list.
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, Mapping) or part.get("type") != "text":
                raise _BadRequest("message content parts must be {'type': 'text', 'text': ...}")
            parts.append(str(part.get("text") or ""))
        return "".join(parts)
    raise _BadRequest("message content must be a string or a list of text parts")


def _tool_choice(choice: object, tools: list[dict]) -> object:
    # tool_choice is honored, not silently forced to auto: a client that asks
    # for 'none' on a finalization turn must be able to trust that no tool
    # call comes back.
    if choice is None or choice == "auto":
        return "auto" if tools else None
    if isinstance(choice, str) and choice in {"none", "required"}:
        return choice
    if isinstance(choice, Mapping) and choice.get("type") == "function":
        function = choice.get("function")
        name = function.get("name") if isinstance(function, Mapping) else None
        if isinstance(name, str) and name:
            return {"type": "function", "name": name}
    raise _BadRequest("tool_choice must be 'auto', 'none', 'required', or a named function choice")


class _Upstream:
    def __init__(self, auth_path: Path, proxy: str | None, timeout: float) -> None:
        self._auth_path = auth_path
        self._proxy = proxy
        self._timeout = timeout

    def _credentials(self) -> tuple[str, str]:
        auth = json.loads(self._auth_path.read_text(encoding="utf-8"))
        tokens = auth.get("tokens", {})
        return tokens["access_token"], tokens.get("account_id", "")

    def responses(self, payload: Mapping[str, object]) -> dict:
        token, account = self._credentials()
        request = urllib.request.Request(
            UPSTREAM,
            data=json.dumps(payload, allow_nan=False).encode(),
            headers={
                "Authorization": f"Bearer {token}",
                "chatgpt-account-id": account,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "OpenAI-Beta": "responses=experimental",
                "originator": "codex_cli_rs",
                "User-Agent": "codex_cli_rs",
            },
            method="POST",
        )
        handlers = [urllib.request.ProxyHandler({"https": self._proxy})] if self._proxy else None
        opener = urllib.request.build_opener(*(handlers or []))
        try:
            with opener.open(request, timeout=self._timeout) as response:
                return _aggregate_sse(response)
        except urllib.error.HTTPError as exc:
            detail = exc.read(400).decode(errors="replace")
            raise RuntimeError(f"upstream {exc.code}: {detail}") from exc


def _aggregate_sse(response) -> dict:
    items: list[dict] = []
    usage: dict = {}
    status = "completed"
    terminated = False
    for raw in response:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            break
        event = json.loads(data)
        kind = event.get("type")
        if kind == "response.output_item.done":
            items.append(event["item"])
        elif kind in {"response.completed", "response.incomplete"}:
            # An incomplete response (output/context limit) is a legitimate
            # terminal event mapped to finish_reason "length", not a
            # truncated stream.
            terminated = True
            finished = event["response"]
            usage = finished.get("usage") or {}
            status = finished.get("status", "completed")
        elif kind == "response.failed":
            terminated = True
            raise RuntimeError(
                f"upstream response failed: {event.get('response', {}).get('error')}"
            )
    if not terminated:
        # A stream that ends without a terminal event is a truncated response,
        # never a silently-completed one.
        raise RuntimeError("upstream stream ended without a terminal event")
    return {"items": items, "usage": usage, "status": status}


def _chat_to_responses(body: Mapping[str, object], default_effort: str) -> dict:
    model, effort = split_model(str(body.get("model", "")), default_effort)
    instructions_parts = []
    inputs: list[dict] = []
    for message in body.get("messages") or []:
        role = message.get("role")
        if role == "system":
            instructions_parts.append(_content_text(message.get("content")))
            continue
        tool_calls = message.get("tool_calls") or []
        content = message.get("content")
        if content and role != "tool":
            # The Codex responses backend requires input_text blocks for every
            # input message item, including prior assistant turns.
            inputs.append(
                {
                    "type": "message",
                    "role": role,
                    "content": [{"type": "input_text", "text": _content_text(content)}],
                }
            )
        for call in tool_calls:
            function = call.get("function") or {}
            inputs.append(
                {
                    "type": "function_call",
                    "call_id": call.get("id"),
                    "name": function.get("name"),
                    "arguments": function.get("arguments") or "{}",
                }
            )
        if role == "tool":
            inputs.append(
                {
                    "type": "function_call_output",
                    "call_id": message.get("tool_call_id"),
                    "output": _content_text(message.get("content")),
                }
            )
    tools = []
    for tool in body.get("tools") or []:
        function = tool.get("function") or {}
        tools.append(
            {
                "type": "function",
                "name": function.get("name"),
                "description": function.get("description") or "",
                "parameters": function.get("parameters") or {"type": "object", "properties": {}},
                "strict": False,
            }
        )
    requested_effort = body.get("reasoning_effort")
    if isinstance(requested_effort, str) and requested_effort in EFFORTS:
        effort = requested_effort
    # max_tokens/max_completion_tokens are not forwarded: the upstream
    # responses endpoint rejects output caps, so turn length is bounded only
    # by the session timeout.
    payload: dict[str, object] = {
        "model": model,
        "instructions": "\n\n".join(part for part in instructions_parts if part) or None,
        "input": inputs,
        "tools": tools,
        "tool_choice": _tool_choice(body.get("tool_choice"), tools),
        "reasoning": {"effort": effort},
        "stream": True,
        "store": False,
    }
    return {key: value for key, value in payload.items() if value is not None}


def _responses_to_chat(model: str, aggregated: Mapping[str, object]) -> dict:
    text_parts: list[str] = []
    tool_calls = []
    for item in aggregated.get("items") or []:
        if item.get("type") == "message":
            for block in item.get("content") or []:
                if block.get("type") in {"output_text", "text"}:
                    text_parts.append(block.get("text", ""))
        elif item.get("type") == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    },
                }
            )
    message: dict[str, object] = {"role": "assistant", "content": "".join(text_parts) or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    usage = aggregated.get("usage") or {}
    status = str(aggregated.get("status") or "completed")
    finish = "tool_calls" if tool_calls else ("length" if status == "incomplete" else "stop")
    return {
        "id": f"chatcmpl-loopback-{status}",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


def _stream_chunks(result: Mapping[str, object]) -> list[dict]:
    """Chat-completion SSE chunks for one aggregated completion."""

    choice = result["choices"][0]
    message = choice["message"]
    base = {
        "id": result["id"],
        "object": "chat.completion.chunk",
        "created": result["created"],
        "model": result["model"],
    }
    chunks = [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    ]
    if message.get("content"):
        chunks.append(
            {
                **base,
                "choices": [
                    {"index": 0, "delta": {"content": message["content"]}, "finish_reason": None}
                ],
            }
        )
    for index, call in enumerate(message.get("tool_calls") or []):
        delta_call = {"index": index, "id": call["id"], "type": "function"}
        delta_call["function"] = call["function"]
        chunks.append(
            {
                **base,
                "choices": [
                    {"index": 0, "delta": {"tool_calls": [delta_call]}, "finish_reason": None}
                ],
            }
        )
    chunks.append(
        {
            **base,
            "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
        }
    )
    return chunks


class CodexLoopback:
    """Serves an OpenAI-compatible API backed by the local Codex account.

    Every request must carry ``Authorization: Bearer <api_token>``: the
    loopback fronts the operator's Codex account, and loopback interfaces are
    reachable by any process in the same network namespace. The token is
    random per server instance and travels to the model client through the
    harness ``api_key`` configuration.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_path: str | Path | None = None,
        proxy: str | None = DEFAULT_PROXY,
        timeout: float = 900.0,
        default_effort: str = DEFAULT_EFFORT,
        models: tuple[str, ...] = DEFAULT_MODELS,
        api_token: str | None = None,
        effort_pin: str | None = None,
    ) -> None:
        self._host = host
        self._port = port
        self._auth_path = Path(auth_path or Path.home() / ".codex" / "auth.json")
        self._upstream = _Upstream(self._auth_path, proxy, timeout)
        self._default_effort = default_effort
        self._models = tuple(models)
        if effort_pin is not None and effort_pin not in EFFORTS:
            raise ValueError(f"effort_pin must be one of {sorted(EFFORTS)}")
        self.api_token = api_token or secrets.token_urlsafe(32)
        # An operator-pinned effort outranks any request field: middleboxes on
        # the model path (the Pi harness clamps xhigh to high) must not be
        # able to silently downgrade the configured campaign mode. The tool
        # server in alphahebe.optimization.control.improvement.tools is deliberately separate: its
        # routes and session-token auth are a different contract.
        self._effort_pin = effort_pin
        self._server: ThreadingHTTPServer | None = None

    def chat_completions(self, body: Mapping[str, object]) -> dict:
        effective = dict(body)
        if self._effort_pin:
            effective["reasoning_effort"] = self._effort_pin
        payload = _chat_to_responses(effective, self._default_effort)
        aggregated = self._upstream.responses(payload)
        return _responses_to_chat(str(body.get("model", "")), aggregated)

    def start(self) -> int:
        loopback = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def _authorized(self) -> bool:
                header = self.headers.get("Authorization") or ""
                return header == f"Bearer {loopback.api_token}"

            def do_GET(self):  # noqa: N802
                if not self._authorized():
                    self._respond(401, {"error": {"message": "missing loopback bearer token"}})
                    return
                if self.path == "/v1/models":
                    self._respond(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": m, "object": "model"} for m in loopback._models],
                        },
                    )
                else:
                    self._respond(
                        404,
                        {"error": {"message": "unknown route", "type": "invalid_request_error"}},
                    )

            def do_POST(self):  # noqa: N802
                if not self._authorized():
                    self._respond(401, {"error": {"message": "missing loopback bearer token"}})
                    return
                if self.path != "/v1/chat/completions":
                    self._respond(
                        404,
                        {"error": {"message": "unknown route", "type": "invalid_request_error"}},
                    )
                    return
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                    result = loopback.chat_completions(body)
                    if os.environ.get("ALPHAHEBE_LOOPBACK_DEBUG"):
                        finish = result["choices"][0]["finish_reason"]
                        print(
                            f"[loopback] model={body.get('model')} stream={body.get('stream')} "
                            f"messages={len(body.get('messages') or [])} "
                            f"tools={len(body.get('tools') or [])} finish={finish}",
                            flush=True,
                        )
                    if body.get("stream"):
                        self._respond_stream(200, _stream_chunks(result))
                    else:
                        self._respond(200, result)
                except _BadRequest as exc:
                    self._respond(
                        400, {"error": {"message": str(exc), "type": "invalid_request_error"}}
                    )
                except Exception as exc:
                    # Every failure still answers on the wire: a handler that
                    # dies mid-request closes the socket with no status line
                    # at all (the tool server keeps the same guarantee).
                    if os.environ.get("ALPHAHEBE_LOOPBACK_DEBUG"):
                        print(f"[loopback] ERROR {type(exc).__name__} {exc}", flush=True)
                    self._respond(502, {"error": {"message": str(exc), "type": "loopback_error"}})

            def _respond(self, code: int, payload: Mapping[str, object]) -> None:
                data = json.dumps(payload, allow_nan=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _respond_stream(self, code: int, chunks: list[dict]) -> None:
                self.send_response(code)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for chunk in chunks:
                    self.wfile.write(
                        b"data: " + json.dumps(chunk, allow_nan=False).encode() + b"\n\n"
                    )
                self.wfile.write(b"data: [DONE]\n\n")

        self._server = ThreadingHTTPServer((self._host, self._port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self._server.server_address[1]

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def url(self) -> str:
        assert self._server is not None
        return f"http://{self._host}:{self._server.server_address[1]}/v1"

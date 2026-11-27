"""Credential-free, bounded OpenAI-compatible fixtures for harness probes."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

FIXTURE_ANSWER = "Hebe preflight complete."
_COMMANDS = (
    "cat marker.txt 2>/dev/null; printf 'hebe preflight tool success\\n'",
    "printf 'Compilation error: fixture\\nSegmentation fault: fixture\\n"
    "Time limit exceeded: fixture\\n' >&2; exit 1",
)
_PI_REMAINING_TIME = re.compile(
    r"^(\[Diana runtime budget\] Remaining assistant turns: \d+ "
    r"\(including this response\)\. Remaining task time: )\d+( seconds at request start\.)"
)
_PI_PROCESS_CWD = re.compile(
    r"(?m)^(Current working directory: /[^\n]*/diana-harness-)[\w-]+(/work)$"
)

_PI_PROCESS_CWD_BLOCK = re.compile(r"(?m)^(<cwd>\n/[^\n]*/diana-harness-)[\w-]+(/work\n</cwd>)$")


def _user_content(content):
    # The harness injects the countdown from wall time, not from the candidate.
    if isinstance(content, str):
        return _PI_REMAINING_TIME.sub(r"\g<1><clock>\2", content)
    if isinstance(content, list):
        return [
            {**part, "text": _user_content(part["text"])}
            if isinstance(part, dict) and part.get("type") == "text" and "text" in part
            else part
            for part in content
        ]
    return content


def request_surface(request):
    """Compare the model-visible request, ignoring transport and tool-call IDs."""
    messages = []
    for message in request["messages"]:
        role = message["role"]
        content = message.get("content")
        if role in {"system", "developer"} and isinstance(content, str):
            # Each process solve owns a fresh directory. Its random suffix is
            # runtime noise, not evidence that an extension changed the prompt.
            content = _PI_PROCESS_CWD.sub(r"\1<owned-task>\2", content)
            content = _PI_PROCESS_CWD_BLOCK.sub(r"\1<owned-task>\2", content)
        view = {"role": role, "content": _user_content(content) if role == "user" else content}
        for key in ("name", "reasoning_content"):
            if message.get(key) is not None:
                view[key] = message[key]
        if message.get("tool_calls"):
            view["tool_calls"] = [
                {key: value for key, value in call.items() if key != "id"}
                for call in message["tool_calls"]
            ]
        messages.append(view)
    return {
        "messages": messages,
        "tools": request.get("tools") or [],
        "tool_choice": request.get("tool_choice"),
    }


@contextmanager
def harness_mock_provider(*, exercise_tools=True):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(5)

        def respond(self, value, *, sse=False):
            data = (
                b"".join(b"data: " + json.dumps(row).encode() + b"\n\n" for row in value)
                + b"data: [DONE]\n\n"
                if sse
                else json.dumps(value).encode()
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if sse else "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2_000_000:
                self.send_error(413)
                return
            body = json.loads(self.rfile.read(length))
            if self.path == "/tokenize":
                # Fixture only: the purpose is to drive the real request adapter,
                # not to measure model tokenization or trigger compaction.
                self.respond({"count": max(1, length // 4), "max_model_len": 1_000_000})
                return
            if self.path != "/v1/chat/completions" or len(requests) >= 6:
                self.send_error(400)
                return
            index = len(requests)
            requests.append(request_surface(body))
            available = {tool.get("function", {}).get("name") for tool in body.get("tools") or []}
            reason = "stop"
            delta = {"role": "assistant", "content": FIXTURE_ANSWER}
            if exercise_tools and index < len(_COMMANDS) and "bash" in available:
                reason = "tool_calls"
                delta = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"hebe-probe-{index}",
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"command": _COMMANDS[index]}),
                            },
                        }
                    ],
                }
            base = {"id": f"hebe-probe-{index}", "created": 1, "model": body["model"]}
            usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
            if not body.get("stream"):
                self.respond(
                    {
                        **base,
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": delta, "finish_reason": reason}],
                        "usage": usage,
                    }
                )
                return
            base["object"] = "chat.completion.chunk"
            self.respond(
                [
                    {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
                    {**base, "choices": [], "usage": usage},
                ],
                sse=True,
            )

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield server.server_port, requests
        finally:
            server.shutdown()
            thread.join()


def unchanged_request_reason(parent, candidate):
    if not parent or not candidate:
        raise RuntimeError("Harness preflight did not capture both completed request traces")
    if parent == candidate:
        return (
            "No effect observed in mock-provider requests for the parent and candidate. "
            "The system/context messages, tool definitions and exercised tool feedback "
            "were unchanged. Check the target hook and its trigger; no ALE trial was run."
        )
    return None

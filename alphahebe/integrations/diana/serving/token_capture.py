"""Bounded native-token capture for an owned OpenAI-compatible model service.

The backend returns native IDs before tool parsing. SSE is only a transport
projection of that same completion; training never re-tokenizes CLI text.
"""

from __future__ import annotations

import copy
import hashlib
import json
import secrets
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx

from alphahebe.optimization.lifecycle.contracts.sampling import TokenTurn


class NativeCapture:
    def __init__(
        self, plan, task_id, sample_index, model_name, max_calls, *, require_logprobs=False
    ):
        self.plan, self.model_name, self.max_calls = plan, model_name, max_calls
        self.identity = [plan.seed, plan.round_id, task_id, sample_index]
        self.calls = []
        self.turns = []
        self.failed = False
        self.require_logprobs = require_logprobs

    def prepare(self, request):
        if self.failed or len(self.calls) >= self.max_calls:
            raise ValueError("native capture failed or exhausted its model-call budget")
        if request.get("model") != self.model_name:
            raise ValueError("harness requested a different model")
        messages = request.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("expected nonempty chat messages")
        if request.get("parallel_tool_calls") is False:
            # vLLM can filter parsed calls after generation while retaining all
            # native IDs. Those targets would include actions never executed.
            raise ValueError("post-generation tool-call filtering is not trainable")
        if self.calls:
            previous = self.calls[-1]
            before = previous["request"]["messages"]
            choice = previous["response"]["choices"][0]
            tools = choice["message"].get("tool_calls") or []
            if choice["finish_reason"] != "tool_calls" or not tools:
                raise ValueError("unexpected model call after terminal answer")
            if messages[: len(before)] != before:
                raise ValueError("context reset/compaction is not supported by native capture")
            following = messages[len(before) :]
            if not following or following[0].get("role") != "assistant":
                raise ValueError("missing previous assistant tool call")
            if _tool_identity(following[0].get("tool_calls")) != _tool_identity(tools):
                raise ValueError("harness changed the generated tool calls")
            results = following[1:]
            if len(results) != len(tools) or any(row.get("role") != "tool" for row in results):
                raise ValueError("missing or unexpected tool observations")
            if sorted(row.get("tool_call_id", "") for row in results) != sorted(
                row["id"] for row in tools
            ):
                raise ValueError("tool result identity does not match the generated call")
        # All distribution settings are owned by SamplingPlan, not the CLI defaults.
        allowed = {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "stream",
            "stream_options",
            "max_tokens",
            "max_completion_tokens",
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
        }
        if set(request) - allowed:
            raise ValueError(
                f"unsupported provider request fields: {sorted(set(request) - allowed)}"
            )
        payload = {
            key: copy.deepcopy(request[key])
            for key in ("model", "messages", "tools", "tool_choice", "parallel_tool_calls")
            if key in request
        }
        seed = int.from_bytes(
            hashlib.sha256(json.dumps([*self.identity, len(self.calls)]).encode()).digest()[:4],
            "big",
        )
        payload.update(
            stream=False,
            n=1,
            return_token_ids=True,
            max_tokens=self.plan.max_new_tokens,
            temperature=self.plan.temperature,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            seed=seed,
            chat_template_kwargs={"enable_thinking": False},
        )
        return payload

    def record(self, request, response):
        choices = response.get("choices", [])
        if response.get("model") != self.model_name or len(choices) != 1:
            raise ValueError("completion model/cardinality mismatch")
        choice = choices[0]
        if choice.get("index") != 0 or choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise ValueError("partial, truncated or unsupported completion")
        message = choice.get("message", {})
        if message.get("role") != "assistant":
            raise ValueError("completion is not an assistant message")
        tools = message.get("tool_calls") or []
        if (choice["finish_reason"] == "tool_calls") != bool(tools):
            raise ValueError("tool-call finish reason disagrees with completion")
        if not tools and not message.get("content"):
            raise ValueError("empty final answer")
        prompt = response.get("prompt_token_ids")
        tokens = choice.get("token_ids")
        if not isinstance(prompt, list) or not isinstance(tokens, list) or not tokens:
            raise ValueError("provider omitted native prompt/response token IDs")
        usage = response.get("usage", {})
        if usage.get("prompt_tokens") != len(prompt) or usage.get("completion_tokens") != len(
            tokens
        ):
            raise ValueError("native token count differs from provider usage")
        if len(tokens) > self.plan.max_new_tokens:
            raise ValueError("provider exceeded per-call token budget")
        logprobs = choice.get("native_log_probs")
        if self.require_logprobs and logprobs is None:
            raise ValueError("on-policy capture requires native behavior log probabilities")
        turn = TokenTurn(prompt, tokens, [1] * len(tokens), logprobs)
        self.turns.append(turn)
        self.calls.append({"request": copy.deepcopy(request), "response": copy.deepcopy(response)})

    def finish(self):
        if (
            self.failed
            or not self.calls
            or self.calls[-1]["response"]["choices"][0]["finish_reason"] != "stop"
        ):
            raise ValueError("no complete native-token trajectory")
        return tuple(self.turns)


def _tool_identity(tools):
    """OpenCode reserializes JSON arguments; whitespace is not an action change."""
    if not isinstance(tools, list) or not tools:
        raise ValueError("missing generated tool calls")
    identities = []
    for tool in tools:
        if tool.get("type") != "function":
            raise ValueError("unsupported tool type")
        function = tool["function"]
        identities.append((tool["id"], function["name"], json.loads(function["arguments"])))
    if len({identity[0] for identity in identities}) != len(identities):
        raise ValueError("duplicate tool call identity")
    return identities


def completion_sse(response):
    """One complete delta plus finish/usage; no generated token is reconstructed."""
    choice = response["choices"][0]
    delta = {
        key: choice["message"][key]
        for key in ("role", "content", "tool_calls")
        if key in choice["message"]
    }
    if delta.get("tool_calls"):
        delta["tool_calls"] = [
            dict(tool, index=index) for index, tool in enumerate(delta["tool_calls"])
        ]
    base = {key: response[key] for key in ("id", "created", "model")}
    base["object"] = "chat.completion.chunk"
    chunks = [
        {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
        {**base, "choices": [], "usage": response["usage"]},
    ]
    return (
        "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    ).encode()


class TokenCaptureEndpoint:
    """Single sample, serialized bounded requests; failed/retried calls poison capture."""

    def __init__(self, backend, capture, timeout, *, complete=None):
        self.key = secrets.token_hex(32)
        self.backend, self.capture = backend, capture
        self.client = httpx.Client(trust_env=False, timeout=timeout)
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                # Bound request-line/header reads too, before do_POST can run.
                self.connection.settimeout(timeout)

            def log_message(self, *args):
                pass

            def do_POST(self):
                if (
                    self.path != "/v1/chat/completions"
                    or self.headers.get("Authorization") != "Bearer " + owner.key
                ):
                    self.send_error(403)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= 8 * 1024 * 1024:
                        raise ValueError("request size exceeds capture bound")
                    request = json.loads(self.rfile.read(size))
                    payload = capture.prepare(request)
                    if complete is None:
                        with owner.client.stream(
                            "POST",
                            backend.url + "/v1/chat/completions",
                            json=payload,
                            headers={"Authorization": "Bearer " + backend.key},
                        ) as upstream:
                            upstream.raise_for_status()
                            content = bytearray()
                            for chunk in upstream.iter_bytes():
                                content.extend(chunk)
                                if len(content) > 8 * 1024 * 1024:
                                    raise ValueError("completion size exceeds capture bound")
                        response = json.loads(content)
                    else:
                        # Trusted in-process live token client; never a URL override.
                        response = complete(payload)
                        if len(json.dumps(response).encode()) > 8 * 1024 * 1024:
                            raise ValueError("completion size exceeds capture bound")
                    capture.record(payload, response)
                    body = (
                        completion_sse(response)
                        if request.get("stream")
                        else json.dumps(response).encode()
                    )
                    self.send_response(200)
                    self.send_header(
                        "Content-Type",
                        "text/event-stream" if request.get("stream") else "application/json",
                    )
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as error:
                    capture.failed = True
                    print(
                        f"Native token capture failed: {type(error).__name__}: {error}", flush=True
                    )
                    try:
                        self.send_error(
                            502, "native training capture failed; retry is not trainable"
                        )
                    except OSError:
                        pass  # Disconnected clients still leave capture poisoned.

        try:
            self.server = HTTPServer(("127.0.0.1", 0), Handler)
        except BaseException:
            self.client.close()
            raise
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("capture endpoint is closed")
        try:
            self.thread.start()
        except BaseException:
            with suppress(Exception):
                self.close()
            raise
        return self

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.thread.is_alive():
                self.server.shutdown()
                self.thread.join(timeout=5)
        finally:
            try:
                self.server.server_close()
            finally:
                self.client.close()

    def __exit__(self, *args):
        self.close()

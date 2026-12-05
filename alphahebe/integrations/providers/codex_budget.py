"""A proposal-scoped Responses gateway with shared retry and token accounting."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


class ProposalBudgetGateway:
    """Reserve one response at a time; charge missing usage conservatively."""

    def __init__(self, base_url, *, calls, output_tokens, timeout, proxy=None, credential=None):
        self.base_url = base_url.rstrip("/")
        self.call_limit, self.token_limit = calls, output_tokens
        self.calls = self.output_tokens = 0
        self.timeout = timeout
        self.credential = credential
        self.lock = threading.Lock()
        self.opener = build_opener(ProxyHandler({"https": proxy, "http": proxy} if proxy else {}))
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                if self.path != "/responses":
                    self.send_error(404)
                    return
                with gateway.lock:
                    remaining = gateway.token_limit - gateway.output_tokens
                    if gateway.calls >= gateway.call_limit or remaining <= 0:
                        self.send_error(429, "Proposal budget exhausted")
                        return
                    try:
                        length = int(self.headers.get("Content-Length", "0"))
                        if not 0 < length <= 8_000_000:
                            raise ValueError("Unbounded Responses request")
                        payload = json.loads(self.rfile.read(length))
                        if not isinstance(payload, dict):
                            raise ValueError("Responses request must be an object")
                        requested = payload.get("max_output_tokens", remaining)
                        if type(requested) is not int or requested <= 0:
                            raise ValueError("Invalid max_output_tokens")
                        cap = min(remaining, requested)
                        payload["max_output_tokens"] = cap
                    except (ValueError, TypeError):
                        self.send_error(400, "Invalid Responses request")
                        return
                    gateway.calls += 1
                    # A transport interruption may hide billable generation.
                    gateway.output_tokens += cap
                    headers = {"Content-Type": "application/json"}
                    for key in (
                        "Authorization",
                        "OpenAI-Organization",
                        "OpenAI-Project",
                        "ChatGPT-Account-Id",
                    ):
                        if value := self.headers.get(key):
                            headers[key] = value
                    if gateway.credential:
                        headers["Authorization"] = "Bearer " + gateway.credential
                    request = Request(
                        gateway.base_url + "/responses",
                        data=json.dumps(payload).encode(),
                        headers=headers,
                    )
                    try:
                        with gateway.opener.open(request, timeout=gateway.timeout) as response:
                            body = response.read()
                            content_type = response.headers.get("Content-Type", "application/json")
                        usage = None
                        if "event-stream" in content_type:
                            for line in body.splitlines():
                                if line.startswith(b"data: ") and line != b"data: [DONE]":
                                    event = json.loads(line[6:])
                                    if event.get("type") in {
                                        "response.completed",
                                        "response.incomplete",
                                    }:
                                        usage = event["response"].get("usage")
                        else:
                            usage = json.loads(body).get("usage")
                        tokens = (usage or {}).get("output_tokens")
                        if type(tokens) is int and tokens >= 0:
                            gateway.output_tokens -= cap - tokens
                            if tokens > cap:
                                self.send_error(502, "Provider exceeded the response allowance")
                                return
                        else:
                            self.send_error(502, "Missing bounded response usage")
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    except (OSError, ValueError, KeyError, TypeError, AttributeError, HTTPError):
                        self.send_error(502, "Proposer provider request failed")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    @property
    def usage(self):
        return {"model_calls": self.calls, "output_tokens": self.output_tokens}

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

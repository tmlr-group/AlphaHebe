"""External physical-dispatch guard and actual request/usage journal."""

import http.client
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit


class Guard:
    def __init__(self, protocol, upstream, journal):
        endpoint = urlsplit(upstream)
        if endpoint.scheme != "http" or endpoint.hostname != "127.0.0.1" or endpoint.port is None:
            raise ValueError("qualification permits an explicit local HTTP model endpoint only")
        self.protocol, self.endpoint, self.journal = protocol, endpoint, journal
        self.active = None
        self.counts = {}
        self.lock = threading.Lock()

    def admit(self, path, body):
        parts = path.strip("/").split("/")
        if len(parts) != 5 or parts[2:] != ["v1", "chat", "completions"]:
            raise ValueError("unsupported request path")
        mode, kind = parts[:2]
        if mode != self.active or kind not in {"task", "reflection", "external"}:
            raise ValueError("request is not in the active fixed recipe")
        limit = self.protocol["limits"][kind]
        if (
            set(body) != {"model", "messages", "temperature", "max_tokens", "chat_template_kwargs"}
            or body["model"] != self.protocol["model"]
            or type(body["temperature"]) not in (int, float)
            or body["temperature"] != 0
            or type(body["max_tokens"]) is not int
            or body["max_tokens"] != limit["max_tokens"]
            or body["chat_template_kwargs"] != {"enable_thinking": False}
            or type(body["chat_template_kwargs"].get("enable_thinking")) is not bool
        ):
            raise ValueError("actual wire controls differ from the frozen protocol")
        with self.lock:
            key = (mode, kind)
            if self.counts.get(key, 0) >= limit["calls"]:
                raise ValueError("physical call budget exhausted")
            self.counts[key] = self.counts.get(key, 0) + 1
            number = sum(self.counts.values())
            if number > self.protocol["limits"]["total_model_calls"]:
                raise ValueError("aggregate physical call budget exhausted")
        return {
            "mode": mode,
            "kind": kind,
            "ordinal": number,
            "request": body,
            "started_monotonic": time.monotonic(),
            "status": "dispatched",
        }, limit

    def append(self, event):
        with self.lock:
            with self.journal.open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

    def server(self):
        guard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                event = None
                connection = None
                try:
                    size = int(self.headers["Content-Length"])
                    if not 0 < size <= 1024 * 1024:
                        raise ValueError("bounded JSON request required")
                    body = json.loads(self.rfile.read(size))
                    event, limit = guard.admit(self.path, body)
                    guard.append(event)
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", guard.endpoint.port, timeout=limit["timeout_s"]
                    )
                    connection.request(
                        "POST",
                        guard.endpoint.path.rstrip("/") + "/chat/completions",
                        body=json.dumps(body),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer local",
                        },
                    )
                    response = connection.getresponse()
                    content = response.read(2 * 1024 * 1024 + 1)
                    if len(content) > 2 * 1024 * 1024:
                        raise ValueError("model response exceeded bound")
                    payload = json.loads(content)
                    guard.append(
                        {
                            **event,
                            "status": "returned",
                            "response_status": response.status,
                            "response": payload,
                            "completed_monotonic": time.monotonic(),
                        }
                    )
                    self.send_response(response.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                except Exception as exc:
                    guard.append(
                        {
                            "status": "uncertain" if event else "rejected",
                            "event": event,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    self.send_error(502, "bounded qualification dispatch failed")
                finally:
                    if connection:
                        connection.close()

        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)

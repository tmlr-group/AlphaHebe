"""Keep ChatGPT credentials in the trusted local broker, outside Codex tools."""

from __future__ import annotations

import base64
import hmac
import json
import os
import queue
import secrets
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

CHATGPT_RESPONSES = "https://chatgpt.com/backend-api/codex/responses"
TOKEN_POLICY = "observe_then_reject"


class ChatGPTLogin:
    """Read the existing login; only the native auth manager may refresh it."""

    def __init__(self, auth_file, *, codex, timeout=30):
        self.path = Path(auth_file).expanduser().absolute()
        if self.path.name != "auth.json":
            raise ValueError("Use the native Codex auth.json credential store")
        self.codex, self.timeout = codex, timeout
        self.headers()  # Fail before accepting work, without model generation.

    def _read(self):
        info = self.path.lstat()
        if (
            self.path.is_symlink()
            or not self.path.is_file()
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
            or info.st_size > 100_000
        ):
            raise ValueError("Codex login must be an owner-only regular auth file")
        value = json.loads(self.path.read_text())
        tokens = value.get("tokens") or {}
        if value.get("auth_mode") != "chatgpt" or not tokens.get("access_token"):
            raise ValueError("An existing Codex ChatGPT login is required")
        return tokens

    def headers(self):
        tokens = self._read()
        try:
            part = tokens["access_token"].split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
            expires = claims.get("exp")
        except (ValueError, IndexError, KeyError):
            expires = None
        if isinstance(expires, (int, float)) and expires <= time.time() + 60:
            self._refresh()
            tokens = self._read()
            try:
                part = tokens["access_token"].split(".")[1]
                refreshed = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
            except (ValueError, IndexError, KeyError):
                raise RuntimeError(
                    "Native login did not provide a refreshed token; sign in locally again"
                ) from None
            if (
                not isinstance(refreshed.get("exp"), (int, float))
                or refreshed["exp"] <= time.time()
            ):
                raise RuntimeError("Native login is still expired; sign in locally again")
        headers = {"Authorization": "Bearer " + tokens["access_token"]}
        if account := tokens.get("account_id"):
            headers["ChatGPT-Account-Id"] = account
        return headers

    def _refresh(self):
        # This trusted process receives no proposal or tool input. It uses the
        # user's own auth manager and file locking; credentials never enter RPC.
        messages = [
            {
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "hebe-auth", "version": "1"}},
            },
            {"method": "initialized", "params": {}},
            {"id": 2, "method": "account/read", "params": {"refreshToken": True}},
        ]
        env = {
            k: os.environ[k]
            for k in ("PATH", "HOME", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")
            if k in os.environ
        }
        env["CODEX_HOME"] = str(self.path.parent)
        process = subprocess.Popen(
            [self.codex, "app-server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        replies = queue.Queue()

        def read():
            try:
                for line in process.stdout:
                    replies.put(json.loads(line))
            except (OSError, ValueError):
                pass
            finally:
                replies.put(None)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        deadline = time.monotonic() + self.timeout
        try:
            for message in messages:
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()
                if "id" not in message:
                    continue
                while True:
                    value = replies.get(timeout=max(0.01, deadline - time.monotonic()))
                    if value is None:
                        raise RuntimeError("Native Codex login manager exited")
                    if value.get("id") == message["id"]:
                        if "error" in value or "result" not in value:
                            raise RuntimeError("Native Codex login refresh failed")
                        break
        except queue.Empty:
            raise RuntimeError(
                "Native Codex login refresh timed out; sign in locally again"
            ) from None
        finally:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()
            reader.join(timeout=1)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise ValueError("The local login broker does not forward redirects")


class LoginBudgetGateway:
    """Hard request cap; usage-based token rejection, explicitly not truncation.

    ChatGPT plan inference does not support max_output_tokens. One response may
    exceed the remaining allowance. It is charged in full, withheld from Codex,
    and permanently closes this proposal's gate. No later candidate is admitted.
    """

    def __init__(
        self, *, login, model, effort, calls, output_tokens, timeout, proxy=None, unix_socket=False
    ):
        self.login, self.model, self.effort = login, model, effort
        self.call_limit, self.token_limit = calls, output_tokens
        self.calls = self.output_tokens = 0
        self.input_tokens = 0
        self.input_usage_known = True
        self.output_usage_known = True
        self.failure_detail = None
        self.failure = None
        self.timeout = timeout
        self.deadline = time.monotonic() + timeout
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.opener = build_opener(
            _NoRedirect(), ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
        )
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                self.connection.settimeout(max(0.1, gateway.deadline - time.monotonic()))

            def log_message(self, *_):
                pass

            def do_POST(self):
                if self.path not in {"/responses", "/responses/compact"}:
                    self.send_error(404)
                    return
                if not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + gateway.token
                ):
                    self.send_error(401)
                    return
                with gateway.lock:
                    compact = self.path.endswith("/compact")
                    if time.monotonic() >= gateway.deadline:
                        gateway.failure = "deadline"
                    if (
                        gateway.failure
                        or gateway.calls >= gateway.call_limit
                        or gateway.output_tokens >= gateway.token_limit
                    ):
                        gateway.failure = gateway.failure or (
                            "call_limit" if gateway.calls >= gateway.call_limit else "token_limit"
                        )
                        self.send_error(429, "Proposal allowance exhausted")
                        return
                    try:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 8_000_000 or self.headers.get("Content-Encoding"):
                            raise ValueError("Unbounded or encoded request")
                        payload = json.loads(self.rfile.read(size))
                        if not isinstance(payload, dict) or payload.get("model") != gateway.model:
                            raise ValueError("Unexpected model")
                        if (
                            not compact
                            and payload.get("reasoning", {}).get("effort") != gateway.effort
                        ):
                            raise ValueError("Unexpected reasoning effort")
                        # Match the documented ChatGPT plan dialect. No prompt,
                        # input item, tool or reasoning content is rewritten.
                        for name in (
                            "max_output_tokens",
                            "max_tool_calls",
                            "metadata",
                            "temperature",
                            "top_p",
                            "truncation",
                            "prompt_cache_retention",
                            "safety_identifier",
                            "user",
                        ):
                            payload.pop(name, None)
                        if not compact:
                            payload.update(store=False, stream=True)
                    except (ValueError, TypeError, AttributeError):
                        self.send_error(400, "Invalid Codex model request")
                        return
                    gateway.calls += 1
                    headers = {
                        "Content-Type": "application/json",
                        "Accept": "application/json" if compact else "text/event-stream",
                        "originator": "codex_cli_rs",
                    }
                    for name in ("User-Agent", "Version", "Session_id", "OpenAI-Beta"):
                        if value := self.headers.get(name):
                            headers[name] = value
                    try:
                        headers.update(gateway.login.headers())
                        request = Request(
                            CHATGPT_RESPONSES + ("/compact" if compact else ""),
                            json.dumps(payload).encode(),
                            headers,
                        )
                        with gateway.opener.open(
                            request, timeout=max(0.1, gateway.deadline - time.monotonic())
                        ) as response:
                            chunks, total = [], 0
                            while True:
                                if time.monotonic() >= gateway.deadline:
                                    raise TimeoutError("Proposal response exceeded its deadline")
                                chunk = response.read1(min(65536, 64_000_001 - total))
                                if not chunk:
                                    break
                                chunks.append(chunk)
                                total += len(chunk)
                                if total > 64_000_000:
                                    raise ValueError("Unbounded response")
                            body = b"".join(chunks)
                            content_type = response.headers.get("Content-Type", "")
                        # The native ChatGPT transport can omit Content-Type.
                        # Accept only its recognizable framing; terminal usage
                        # and the native protocol still have to validate below.
                        if not content_type:
                            if compact and body.lstrip().startswith(b"{"):
                                content_type = "application/json"
                            elif not compact and body.startswith((b"event: ", b"data: ")):
                                content_type = "text/event-stream"
                        if (
                            len(body) > 64_000_000
                            or ("application/json" if compact else "event-stream")
                            not in content_type
                        ):
                            raise ValueError("Unbounded or unexpected response")
                        usage = json.loads(body).get("usage") if compact else None
                        if not compact:
                            for line in body.splitlines():
                                if line.startswith(b"data: ") and line != b"data: [DONE]":
                                    event = json.loads(line[6:])
                                    if event.get("type") in {
                                        "response.completed",
                                        "response.incomplete",
                                    }:
                                        usage = event["response"].get("usage")
                        tokens = (usage or {}).get("output_tokens")
                        if type(tokens) is not int or tokens < 0:
                            raise ValueError("Missing output usage")
                        input_tokens = (usage or {}).get("input_tokens")
                        if type(input_tokens) is int and input_tokens >= 0:
                            gateway.input_tokens += input_tokens
                        else:
                            gateway.input_usage_known = False
                        gateway.output_tokens += tokens  # Includes reasoning, never double-counted.
                        if gateway.output_tokens > gateway.token_limit:
                            gateway.failure = "token_limit"
                            self.send_error(429, "Proposal output allowance exceeded")
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    except (
                        OSError,
                        ValueError,
                        KeyError,
                        TypeError,
                        AttributeError,
                        RuntimeError,
                        HTTPError,
                    ) as error:
                        # Unknown billable effects use the full remaining budget;
                        # never retry under a fresh allowance after lost usage.
                        gateway.input_usage_known = gateway.output_usage_known = False
                        gateway.failure_detail = {
                            "exception_type": type(error).__name__,
                            "http_status": error.code if isinstance(error, HTTPError) else None,
                        }
                        gateway.output_tokens = max(gateway.output_tokens, gateway.token_limit)
                        gateway.failure = gateway.failure or "unverified_usage"
                        self.send_error(502, "Local Codex transport failed; allowance closed")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.unix_path = self.unix_server = self.unix_thread = self.unix_directory = None
        if unix_socket:
            from socketserver import ThreadingUnixStreamServer

            self.unix_directory = tempfile.TemporaryDirectory(prefix="hebe-login-")
            self.unix_path = Path(self.unix_directory.name) / "gateway.sock"
            try:
                self.unix_server = ThreadingUnixStreamServer(str(self.unix_path), Handler)
                self.unix_path.chmod(0o600)
                self.unix_server.daemon_threads = True
                self.unix_thread = threading.Thread(
                    target=self.unix_server.serve_forever, daemon=True
                )
            except BaseException:
                self.server.server_close()
                self.unix_directory.cleanup()
                raise

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    @property
    def usage(self):
        return {"model_calls": self.calls, "output_tokens": self.output_tokens}

    @property
    def provider_usage(self):
        return {
            "input_tokens": self.input_tokens if self.input_usage_known else None,
            "output_tokens": self.output_tokens if self.output_usage_known else None,
        }

    def __enter__(self):
        self.thread.start()
        if self.unix_thread:
            self.unix_thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        if self.unix_server:
            self.unix_server.shutdown()
            self.unix_server.server_close()
            self.unix_thread.join()
            self.unix_directory.cleanup()

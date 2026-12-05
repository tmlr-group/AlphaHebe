"""Authenticated loopback RPC for public CodeProposal work, with durable receipts.

SSH carries this protocol between the solver and proposer hosts. Neither protocol
direction contains the ChatGPT login, evaluator paths or private judge records.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.providers.codex_login import TOKEN_POLICY, _NoRedirect
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
    ProposalRequest,
)

SCHEMA = "alphahebe.codex-bridge.v1"
_ID = re.compile(r"[a-f0-9]{32}\Z")


def _request(value):
    if not isinstance(value, dict) or set(value) != {
        "iteration",
        "objective",
        "population",
        "observations",
        "frontier",
    }:
        raise ValueError("Unexpected public proposal request")
    if type(value["iteration"]) is not int or value["iteration"] < 0:
        raise ValueError("Invalid proposal iteration")
    if not isinstance(value["objective"], str) or not isinstance(value["population"], dict):
        raise ValueError("Invalid objective or population")
    if not isinstance(value["observations"], list) or not isinstance(value["frontier"], dict):
        raise ValueError("Invalid public observations or frontier")
    return ProposalRequest(**{**value, "observations": tuple(value["observations"])})


class CodexBridge:
    """One local execution owner. Unknown effects are retained, never replayed."""

    def __init__(
        self, proposer, *, workspace, token, port=0, slots=None, queue_timeout_seconds=3600
    ):
        if (
            type(queue_timeout_seconds) not in (int, float)
            or not math.isfinite(queue_timeout_seconds)
            or queue_timeout_seconds <= 0
        ):
            raise ValueError("Bridge queue timeout must be positive and finite")
        if len(token) < 32:
            raise ValueError("Bridge token must contain at least 32 characters")
        self.proposer = proposer
        self.slots = slots
        self.queue_timeout = queue_timeout_seconds
        self.root = Path(workspace).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        import fcntl

        self.owner = (self.root / "owner.lock").open("a")
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.owner.close()
            raise RuntimeError("Another process owns this bridge workspace") from None
        self.identity = {"schema": SCHEMA, **proposer.identity}
        if slots is not None:
            self.identity["admission"] = {
                "max_active_proposals": slots.limit,
                "queue_timeout_seconds": queue_timeout_seconds,
            }
        self.identity_digest = digest(self.identity)
        self.lock = threading.RLock()
        self.scope = None
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def handle_rpc(self):
                if not hmac.compare_digest(
                    self.headers.get("Authorization", ""), "Bearer " + token
                ):
                    self.send_error(401)
                    return
                self.connection.settimeout(bridge.proposer.timeout + 10)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if size < 0 or size > 8_000_000:
                        raise ValueError("Unbounded bridge request")
                    value = json.loads(self.rfile.read(size)) if size else {}
                    with bridge.lock:
                        result = bridge.dispatch(self.command, self.path, value)
                    body = json.dumps(result).encode()
                    self.send_response(200)
                except (ValueError, TypeError, KeyError):
                    body = b'{"error":"invalid_bridge_request"}'
                    self.send_response(400)
                except RuntimeError:
                    body = b'{"error":"unknown_or_conflicting_effects; inspect local receipts"}'
                    self.send_response(409)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # Receipt was saved before sending; no replacement work.

            do_GET = do_POST = handle_rpc

        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except BaseException:
            self.owner.close()
            raise
        self.server.daemon_threads = True
        self.stopped = threading.Event()
        self.lease_thread = threading.Thread(target=self._expire_scopes, daemon=True)
        self.lease_thread.start()

    def _expire_scopes(self):
        while not self.stopped.wait(0.2):
            with self.lock:
                if self.scope and time.monotonic() >= self.scope["deadline"]:
                    self._close_scope()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def _close_scope(self):
        if self.scope:
            state = self.scope
            self.scope = None
            try:
                state["context"].__exit__(None, None, None)
            finally:
                if state.get("slot"):
                    state["slot"].close()
            write_json(
                self.root / ("scope-" + state["id"] + ".json"),
                {
                    "status": "closed",
                    "identity": self.identity_digest,
                    "usage": state["gateway"].usage,
                    "queue_wait_seconds": state.get("queue_wait_seconds", 0),
                },
            )

    def dispatch(self, method, path, value):
        if method == "GET" and path == "/identity":
            return {"identity": self.identity, "digest": self.identity_digest}
        if method == "GET" and path.startswith("/requests/"):
            identifier = path.removeprefix("/requests/")
            if not _ID.fullmatch(identifier):
                raise ValueError("Invalid receipt ID")
            receipt = self.root / identifier / "receipt.json"
            if not receipt.is_file():
                raise RuntimeError("Request outcome is not known")
            return self._read_receipt(receipt)
        if method != "POST" or not isinstance(value, dict):
            raise ValueError("Unknown bridge operation")
        if path == "/scopes/open":
            if (
                set(value) != {"id", "identity"}
                or value["identity"] != self.identity_digest
                or not _ID.fullmatch(value["id"])
            ):
                raise ValueError("Invalid scope identity")
            if self.scope and time.monotonic() >= self.scope["deadline"]:
                self._close_scope()
            if self.scope:
                if self.scope["id"] == value["id"]:
                    return {"id": value["id"], "usage": self.scope["gateway"].usage}
                raise RuntimeError("Another proposal owns the local allowance")
            record = self.root / ("scope-" + value["id"] + ".json")
            if record.exists():
                raise RuntimeError("A historical allowance cannot be reopened")
            queued_at = time.monotonic()
            slot = (
                self.slots.acquire(timeout=self.queue_timeout, stopped=self.stopped)
                if self.slots is not None
                else None
            )
            try:
                write_json(record, {"status": "opening", "identity": self.identity_digest})
                context = self.proposer.proposal_scope()
                gateway = context.__enter__()
            except BaseException:
                if slot:
                    slot.close()
                raise
            self.scope = {
                "id": value["id"],
                "context": context,
                "gateway": gateway,
                "deadline": time.monotonic() + self.proposer.timeout,
                "slot": slot,
                "queue_wait_seconds": time.monotonic() - queued_at,
            }
            write_json(
                record,
                {
                    "status": "open",
                    "identity": self.identity_digest,
                    "queue_wait_seconds": time.monotonic() - queued_at,
                },
            )
            return {"id": value["id"], "usage": gateway.usage}
        if path == "/scopes/close":
            if set(value) != {"id"}:
                raise ValueError("Invalid scope close")
            if self.scope is None or self.scope["id"] != value["id"]:
                raise RuntimeError("Scope is not the active owner")
            usage = self.scope["gateway"].usage
            self._close_scope()
            return {"usage": usage}
        if path != "/propose" or set(value) != {
            "id",
            "scope",
            "identity",
            "request",
            "timeout_seconds",
        }:
            raise ValueError("Invalid proposal envelope")
        if value["identity"] != self.identity_digest or not _ID.fullmatch(value["id"]):
            raise ValueError("Unexpected proposer identity or request ID")
        request = _request(value["request"])
        limit = value["timeout_seconds"]
        if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Invalid request deadline")
        request_digest = digest(value)
        directory = self.root / value["id"]
        if directory.exists():
            if json.loads((directory / "intent.json").read_text())["digest"] != request_digest:
                raise RuntimeError("Request ID was reused for different input")
            receipt = directory / "receipt.json"
            if receipt.is_file():
                return self._read_receipt(receipt)
            raise RuntimeError("Earlier external effects are unknown; refusing replay")
        if not self.scope or self.scope["id"] != value["scope"]:
            raise RuntimeError("A live proposal allowance is required")
        remaining = self.scope["deadline"] - time.monotonic()
        if remaining <= 0:
            self._close_scope()
            raise RuntimeError("Proposal allowance expired")
        directory.mkdir(mode=0o700)
        write_json(directory / "intent.json", {"digest": request_digest, "envelope": value})
        # Use a per-request local workspace: client iteration numbers can repeat
        # between independent tasks, but their work must never overlap.
        self.proposer.workspace = directory / "codex"
        try:
            proposal = self.proposer.propose_with_timeout(request, timeout_s=min(remaining, limit))
            result = {
                "status": "complete",
                "request_id": value["id"],
                "request_digest": request_digest,
                "identity": self.identity_digest,
                "proposal": asdict(proposal),
            }
        except ProposalRejected as error:
            result = {
                "status": "rejected",
                "request_id": value["id"],
                "request_digest": request_digest,
                "identity": self.identity_digest,
                "kind": error.kind,
                "interaction": error.interaction,
            }
        except Exception as error:
            result = {
                "status": "failed",
                "request_id": value["id"],
                "request_digest": request_digest,
                "identity": self.identity_digest,
                "failure_type": type(error).__name__,
                "budget_usage": self.scope["gateway"].usage,
            }
        result["receipt_digest"] = digest(result)
        write_json(directory / "receipt.json", result)
        return result

    @staticmethod
    def _read_receipt(path):
        value = json.loads(path.read_text())
        if value.get("receipt_digest") != digest(
            {k: v for k, v in value.items() if k != "receipt_digest"}
        ):
            raise RuntimeError("Retained bridge receipt was modified")
        return value

    def close(self):
        self.stopped.set()
        self.lease_thread.join()
        with self.lock:
            self._close_scope()
        self.server.server_close()
        self.owner.close()


class RemoteCodexProposer:
    """Hebe's existing CodeProposer port over a pinned, loopback SSH tunnel."""

    @staticmethod
    def validate_options(
        *,
        model,
        bridge_url,
        bridge_token_env,
        server_identity,
        reasoning_effort="medium",
        max_model_calls=32,
        output_tokens=65536,
        output_budget_policy=TOKEN_POLICY,
        timeout_seconds=300,
        queue_timeout_seconds=3600,
    ):
        url = urlsplit(bridge_url)
        if (
            url.scheme != "http"
            or url.hostname != "127.0.0.1"
            or not url.port
            or url.path not in {"", "/"}
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("Remote Codex bridge must be an explicit loopback HTTP endpoint")
        if not re.fullmatch(r"[a-f0-9]{64}", server_identity or ""):
            raise ValueError("Pin the local bridge identity digest")
        if not isinstance(bridge_token_env, str) or not bridge_token_env.isidentifier():
            raise ValueError("Bridge token must reference an environment variable")
        if (
            not isinstance(model, str)
            or not model
            or reasoning_effort not in {"low", "medium", "high", "xhigh", "max"}
        ):
            raise ValueError("Invalid remote Codex model or effort")
        if any(type(v) is not int or v <= 0 for v in [max_model_calls, output_tokens]):
            raise ValueError("Remote Codex budgets must be positive integers")
        if output_budget_policy != TOKEN_POLICY:
            raise ValueError("Local login uses observe_then_reject token accounting")
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("Remote Codex timeout must be positive and finite")
        if (
            type(queue_timeout_seconds) not in (int, float)
            or not math.isfinite(queue_timeout_seconds)
            or queue_timeout_seconds <= 0
        ):
            raise ValueError("Remote Codex queue timeout must be positive and finite")

    def __init__(
        self,
        *,
        workspace,
        model,
        bridge_url,
        bridge_token_env,
        server_identity,
        reasoning_effort="medium",
        max_model_calls=32,
        output_tokens=65536,
        output_budget_policy=TOKEN_POLICY,
        timeout_seconds=300,
        queue_timeout_seconds=3600,
    ):
        settings = dict(
            model=model,
            bridge_url=bridge_url,
            bridge_token_env=bridge_token_env,
            server_identity=server_identity,
            reasoning_effort=reasoning_effort,
            max_model_calls=max_model_calls,
            output_tokens=output_tokens,
            output_budget_policy=output_budget_policy,
            timeout_seconds=timeout_seconds,
            queue_timeout_seconds=queue_timeout_seconds,
        )
        self.validate_options(**settings)
        self.workspace = Path(workspace).resolve()
        self.url, self.token_env, self.timeout = (
            bridge_url.rstrip("/"),
            bridge_token_env,
            timeout_seconds,
        )
        self.server_identity = server_identity
        self.queue_timeout = queue_timeout_seconds
        self.scope_id = None
        self.opener = build_opener(
            _NoRedirect(), ProxyHandler({})
        )  # Never leak the capability to a proxy.
        response = self._rpc("GET", "/identity")
        identity = response["identity"]
        if (
            response["digest"] != server_identity
            or digest(identity) != server_identity
            or identity.get("schema") != SCHEMA
        ):
            raise ValueError("Local proposer identity differs from the frozen descriptor")
        for key in [
            "model",
            "reasoning_effort",
            "max_model_calls",
            "output_tokens",
            "output_budget_policy",
            "timeout_seconds",
        ]:
            if identity.get(key) != settings[key]:
                raise ValueError(f"Local proposer {key} differs from the resolved plan")
        self.identity = {
            "provider": "codex-remote-login",
            "server_identity": server_identity,
            "server": identity,
            "bridge_endpoint_digest": digest(self.url),
        }

    def _rpc(self, method, path, value=None, *, timeout=None):
        token = os.environ.get(self.token_env)
        if not token:
            raise ValueError("Local bridge capability environment is unavailable")
        data = None if value is None else json.dumps(value).encode()
        if data and len(data) > 8_000_000:
            raise ValueError("Public proposal exceeds bridge request limit")
        request = Request(
            self.url + path,
            data=data,
            method=method,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
        )
        try:
            with self.opener.open(request, timeout=timeout or self.timeout + 10) as response:
                body = response.read(8_000_001)
            if len(body) > 8_000_000:
                raise ValueError("Bridge response is unbounded")
            return json.loads(body)
        except (OSError, HTTPError) as error:
            raise RuntimeError(
                "Codex bridge outcome uncertain; inspect the saved request ID before recovery"
            ) from error

    @contextmanager
    def proposal_scope(self):
        if self.scope_id:
            yield self
            return
        self.scope_id = uuid4().hex
        opened = False
        try:
            self._rpc(
                "POST",
                "/scopes/open",
                {"id": self.scope_id, "identity": self.server_identity},
                timeout=self.queue_timeout + 10,
            )
            opened = True
            yield self
        finally:
            identifier, self.scope_id = self.scope_id, None
            if opened:
                try:
                    self._rpc("POST", "/scopes/close", {"id": identifier}, timeout=5)
                except RuntimeError:
                    pass  # Local owner enforces the original deadline; never refill.

    def propose(self, request):
        return self.propose_with_timeout(request, timeout_s=self.timeout)

    def propose_with_timeout(self, request, *, timeout_s):
        directory = self.workspace / f"iteration-{request.iteration:06d}"
        public = json.loads(json.dumps(asdict(request)))
        if directory.exists():
            intent = json.loads((directory / "intent.json").read_text())
            if intent["request"] != public:
                raise ValueError("Saved public proposal input differs")
            receipt = self._rpc("GET", "/requests/" + intent["id"])
        else:
            directory.mkdir(parents=True, mode=0o700)
            with self.proposal_scope():
                intent = {
                    "id": uuid4().hex,
                    "scope": self.scope_id,
                    "identity": self.server_identity,
                    "request": public,
                    "timeout_seconds": min(timeout_s, self.timeout),
                }
                write_json(directory / "intent.json", intent)
                receipt = self._rpc(
                    "POST", "/propose", intent, timeout=min(timeout_s, self.timeout) + 10
                )
        if (
            receipt.get("request_id") != intent["id"]
            or receipt.get("request_digest") != digest(intent)
            or receipt.get("identity") != self.server_identity
            or receipt.get("receipt_digest")
            != digest({k: v for k, v in receipt.items() if k != "receipt_digest"})
        ):
            raise ValueError("Remote proposal receipt does not match its public request")
        write_json(directory / "receipt.json", receipt)
        if receipt["status"] == "rejected":
            raise ProposalRejected(receipt["kind"], receipt["interaction"])
        if receipt["status"] == "failed":
            usage = receipt.get("budget_usage", {})
            if not isinstance(usage, dict) or any(
                type(usage.get(k)) is not int or usage[k] < 0
                for k in ("model_calls", "output_tokens")
            ):
                raise ValueError("Terminal proposer receipt has invalid measured usage")
            if (
                usage["output_tokens"] == 0
                and usage["model_calls"] < self.identity["server"]["max_model_calls"]
            ):
                raise RuntimeError(
                    "Local proposer failed before generating output; "
                    "repair the provider using its retained receipt"
                )
            # A verified terminal failure consumed this proposal. Reopening its
            # allowance would duplicate work; the method must retain a rejected
            # slot and proceed with its original remaining iterations instead.
            raise ProposalRejected(
                "proposer_failed",
                {
                    "failure_type": receipt.get("failure_type"),
                    "budget_usage": usage,
                    "bridge_request_id": intent["id"],
                    "bridge_receipt_digest": receipt["receipt_digest"],
                },
            )
        if receipt["status"] != "complete":
            raise RuntimeError("Local proposer outcome is unresolved; inspect its receipt")
        proposal = CodeProposal(**receipt["proposal"])
        return CodeProposal(
            proposal.parent,
            proposal.files,
            proposal.rationale,
            {
                **proposal.interaction,
                "bridge_request_id": intent["id"],
                "bridge_identity": self.server_identity,
            },
        )

    def reconcile(self, request):
        """Read a previously dispatched proposal; never open a new allowance."""
        if not isinstance(request, dict) or request.get("kind") != "proposal":
            raise ValueError("Proposal reconciliation requires a recorded proposal")
        public = _request(json.loads(json.dumps(request["input"])))
        directory = self.workspace / f"iteration-{public.iteration:06d}"
        if not (directory / "intent.json").is_file():
            return None
        try:
            # The existing-intent branch only GETs the original request receipt.
            result = asdict(self.propose_with_timeout(public, timeout_s=self.timeout))
        except ProposalRejected as error:
            result = {"proposal_failure": {"kind": error.kind, "interaction": error.interaction}}
        return {"request": request, "result": result}

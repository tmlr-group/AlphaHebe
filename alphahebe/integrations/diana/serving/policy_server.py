"""Private HTTP transport for a checkpoint-owned or synchronized policy backend.

The caller must own the loaded checkpoint or the trainer's synchronized client.
This is not an attestation adapter for arbitrary external URLs. Diana's native proxy
owns capture, request normalization and native-token validation; this server only
transports the trusted backend response and binds its actual policy publication.
"""

from __future__ import annotations

import copy
import json
import math
import secrets
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx

from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan

_MAX_BYTES = 8 * 1024 * 1024


class PolicyServer:
    """Serialized, bearer-protected serving boundary; it never captures twice.

    ``complete`` is a trusted in-process native client, not user configuration.
    Without it, ``backend`` must be an owned CheckpointServer. Its URL and secret
    are created by the checkpoint loader rather than accepted from a harness.
    Both completion implementations must enforce their own generation timeout.
    The enclosing worker process group remains the final cancellation boundary.
    """

    def __init__(self, backend, plan, publication, timeout, *, complete=None):
        if not isinstance(plan, SamplingPlan):
            raise TypeError("policy server requires a SamplingPlan")
        if not isinstance(publication, str) or not publication.strip():
            raise ValueError("policy server requires an immutable publication")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("policy server timeout must be positive and finite")
        if not isinstance(backend.model_name, str) or not backend.model_name:
            raise ValueError("policy backend must identify its loaded model")
        if complete is None:
            from alphahebe.integrations.diana.serving.vllm_server import CheckpointServer

            if not isinstance(backend, CheckpointServer) or backend.process is None:
                raise TypeError("HTTP forwarding requires an owned, started checkpoint server")
            if backend.checkpoint.policy != plan.policy:
                raise ValueError("loaded checkpoint differs from the sampling plan")
        elif not callable(complete):
            raise TypeError("native completion must be callable")
        self.backend, self.plan = backend, plan
        self.publication, self.timeout = publication, float(timeout)
        self.complete = complete
        self.key = secrets.token_hex(32)
        self.model_identity = {
            "model_name": backend.model_name,
            "model_revision": publication,
            "tokenizer_digest": plan.policy.tokenizer_digest,
            "chat_template_digest": plan.policy.chat_template_digest,
        }
        self.client = httpx.Client(trust_env=False, timeout=timeout)
        self._started = False
        self._closed = False
        self.server = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                self.connection.settimeout(owner.timeout)

            def log_message(self, *args):
                pass

            def do_POST(self):
                if self.headers.get("Authorization") != "Bearer " + owner.key:
                    self.send_error(403)
                    return
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= _MAX_BYTES or self.headers.get("Transfer-Encoding"):
                        raise ValueError("request exceeds the native policy transport bound")
                    content = self.rfile.read(size)
                    if len(content) != size:
                        raise ValueError("truncated native policy request")
                    request = json.loads(content)
                    body = json.dumps(owner._complete(request), allow_nan=False).encode()
                    if len(body) > _MAX_BYTES:
                        raise ValueError("native policy response exceeds the transport bound")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception:
                    # Neither provider diagnostics nor ephemeral credentials are
                    # returned to the tool-using agent. Diana poisons this episode.
                    try:
                        self.send_error(502, "owned native policy request failed")
                    except OSError:
                        pass

        self._handler = Handler

    def _complete(self, request):
        if not isinstance(request, dict):
            raise TypeError("native policy request must be an object")
        expected = {
            "model": self.backend.model_name,
            "max_tokens": self.plan.max_new_tokens,
            "temperature": self.plan.temperature,
            "stream": False,
            "n": 1,
            "return_token_ids": True,
        }
        if any(request.get(key) != value for key, value in expected.items()):
            raise ValueError("native policy request differs from the authorized sampling plan")
        if self.complete is not None:
            response = self.complete(copy.deepcopy(request))
        else:
            if self.backend.process.poll() is not None:
                raise RuntimeError("owned checkpoint server is no longer running")
            content = bytearray()
            with self.client.stream(
                "POST",
                self.backend.url + "/v1/chat/completions",
                json=request,
                headers={"Authorization": "Bearer " + self.backend.key},
            ) as upstream:
                upstream.raise_for_status()
                for chunk in upstream.iter_bytes():
                    content.extend(chunk)
                    if len(content) > _MAX_BYTES:
                        raise ValueError("native policy response exceeds the transport bound")
            response = json.loads(content)
        if not isinstance(response, dict) or response.get("model") != self.backend.model_name:
            raise ValueError("native backend returned a different model")
        policy = asdict(self.plan.policy)
        # An upstream echo is evidence, never something this bridge may overwrite
        # to conceal a mismatch. Normal vLLM responses omit these extensions.
        for key in ("model_identity", "serving_identity", "model_metadata"):
            if key in response and response[key] != self.model_identity:
                raise ValueError("native backend model identity differs from the owned policy")
        for key in ("policy", "policy_identity", "serving_policy"):
            if key in response and response[key] != policy:
                raise ValueError("native backend policy differs from the owned policy")
        if response.get("policy_publication", self.publication) != self.publication:
            raise ValueError("native backend returned a different policy publication")
        return {
            **response,
            "model_identity": dict(self.model_identity),
            "policy": policy,
            "policy_publication": self.publication,
        }

    def __enter__(self):
        if self._closed or self._started:
            raise RuntimeError("policy server cannot be restarted")
        try:
            self.server = HTTPServer(("127.0.0.1", 0), self._handler)
            self.url = f"http://127.0.0.1:{self.server.server_port}"
            self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
            self.thread.start()
            self._started = True
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self._closed:
            return
        try:
            if self._started:
                self.server.shutdown()
                self.thread.join(timeout=5)
            if self.server is not None:
                self.server.server_close()
        finally:
            self.server = None
            self._closed = True
            self.client.close()

    def __exit__(self, *args):
        self.close()

"""One HTTP request inside the parent's owned, deadline-bounded process group.

Private input/output use inherited unnamed files. No credentials are passed in
argv, logs or exception text. The parent terminates even a stalled DNS lookup or
a peer that continuously trickles headers/body past socket inactivity timeouts.
"""

import json
import math
import ssl
import sys
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
    getproxies_environment,
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A redirect is a second dispatch to a potentially different credential
        # recipient, outside this single-attempt transport contract.
        return None


def request_json(*, url, request, credential, timeout, max_bytes, ambient_proxy=False):
    """Issue one bounded JSON request; return only a credential-free result envelope."""
    import subprocess
    import tempfile
    import time
    from pathlib import Path

    from alphacore.execution.owned_process import run_process_group

    if timeout is not None and (
        type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
    ):
        raise ValueError("HTTP deadline must be positive and finite or None")
    if type(max_bytes) is not int or max_bytes < 1 or type(ambient_proxy) is not bool:
        raise ValueError("Invalid HTTP response capacity or proxy policy")
    deadline = None if timeout is None else time.monotonic() + timeout
    interrupted = {
        "status": "interrupted",
        "message": "Chat deadline expired; request budget consumed",
    }
    with tempfile.TemporaryFile() as inputs, tempfile.TemporaryFile() as outputs:
        inputs.write(
            json.dumps(
                {
                    "url": url,
                    "request": request,
                    "credential": credential,
                    "timeout": timeout,
                    "max_bytes": max_bytes,
                    "ambient_proxy": ambient_proxy,
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        )
        inputs.seek(0)
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return interrupted
        try:
            result = run_process_group(
                [sys.executable, "-I", str(Path(__file__).resolve())],
                stdin=inputs,
                stdout=outputs,
                stderr=subprocess.DEVNULL,
                timeout=remaining,
                terminate_grace=0,
            )
        except subprocess.TimeoutExpired:
            return interrupted
        if result.returncode or deadline is not None and time.monotonic() >= deadline:
            return interrupted
        outputs.seek(0)
        # JSON escaping may expand the already bounded response up to sixfold.
        try:
            record = json.loads(outputs.read(max_bytes * 6 + 4096))
            return interrupted if deadline is not None and time.monotonic() >= deadline else record
        except (ValueError, UnicodeDecodeError):
            return {"status": "error", "message": "Invalid chat worker result"}


def request(settings):
    body = json.dumps(settings["request"], sort_keys=True, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    if settings["credential"]:
        headers["Authorization"] = "Bearer " + settings["credential"]
    message = Request(settings["url"], body, headers)
    try:
        proxies = getproxies_environment() if settings.get("ambient_proxy") else {}
        if proxies.get("all"):
            for scheme in ("http", "https"):
                proxies.setdefault(scheme, proxies["all"])
        proxy = ProxyHandler(proxies)
        with build_opener(proxy, _NoRedirect()).open(
            message, timeout=settings["timeout"]
        ) as response:
            raw = response.read(settings["max_bytes"] + 1)
    except HTTPError as exc:
        transient = exc.code in {408, 429, 500, 502, 503, 504}
        outcome = "budget consumed" if transient else "rejected"
        return {
            "status": "interrupted" if transient else "error",
            "message": f"Chat HTTP {exc.code}; request {outcome}",
        }
    except URLError as exc:
        if isinstance(exc.reason, ssl.SSLCertVerificationError):
            return {"status": "error", "message": "Chat TLS certificate verification failed"}
        return {
            "status": "interrupted",
            "message": "Chat connection interrupted; request budget consumed",
        }
    except TimeoutError:
        return {
            "status": "interrupted",
            "message": "Chat connection interrupted; request budget consumed",
        }
    if len(raw) > settings["max_bytes"]:
        return {"status": "error", "message": "Response exceeds max_response_bytes"}
    try:
        return {"status": "complete", "result": json.loads(raw)}
    except (ValueError, UnicodeDecodeError):
        return {"status": "error", "message": "Chat server did not return JSON"}


if __name__ == "__main__":
    try:
        result = request(json.load(sys.stdin))
    except Exception:
        result = {"status": "error", "message": "Chat request worker failed"}
    json.dump(result, sys.stdout)

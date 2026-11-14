"""One HTTP request inside the parent's owned, deadline-bounded process group.

Private input/output use inherited unnamed files. No credentials are passed in
argv, logs or exception text. The parent terminates even a stalled DNS lookup or
a peer that continuously trickles headers/body past socket inactivity timeouts.
"""

import json
import ssl
import sys
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def request(settings):
    body = json.dumps(settings["request"], sort_keys=True, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    if settings["credential"]:
        headers["Authorization"] = "Bearer " + settings["credential"]
    message = Request(settings["url"], body, headers)
    try:
        with build_opener(ProxyHandler({})).open(message, timeout=settings["timeout"]) as response:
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

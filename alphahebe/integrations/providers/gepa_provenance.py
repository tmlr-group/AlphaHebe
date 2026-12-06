"""Installed GEPA provenance used by durable workflow search identity."""

import hashlib
import json
from importlib.metadata import distribution

PIN = "ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309"


def backend_identity():
    installed = distribution("gepa")
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    if source.get("vcs_info", {}).get("commit_id") != PIN:
        raise RuntimeError("Workflow GEPA requires the exact Git dependency in the gepa extra")
    root = installed.locate_file("gepa")
    checksum = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        checksum.update(str(path.relative_to(root)).encode() + b"\0")
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
    return {"version": installed.version, "commit": PIN, "code_digest": checksum.hexdigest()}

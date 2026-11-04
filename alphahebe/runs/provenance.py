"""Provider-neutral implementation identity for execution and recovery records."""

from __future__ import annotations

import hashlib
import platform
from importlib.metadata import version
from pathlib import Path

from alphacore.identity import component_identity


def core_identity() -> dict:
    measured = component_identity()
    return {
        "package": measured["component"],
        "version": measured["version"],
        "code_digest": measured["package_sha256"],
    }


def implementation_identity() -> dict:
    """Measure Hebe/Core and base dependencies without selecting an integration.

    A changed digest is a new execution binding, not permission to rewrite or
    resume historical records. Backend and provider attestations remain with
    their selected adapters.
    """
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if "node_modules" in relative.parts:
            continue
        executable_resource = (
            path.suffix in {".py", ".json", ".yaml", ".yml", ".mjs", ".ts", ".c", ".Dockerfile"}
            or path.name == "SKILL.md"
        )
        if executable_resource and path.is_file():
            digest.update(str(relative).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "package": "alphahebe",
        "version": version("alphahebe"),
        "code_digest": digest.hexdigest(),
        "core": core_identity(),
        "python": platform.python_version(),
        "dependencies": {"pyyaml": version("pyyaml")},
    }

"""Verify that execution imports the unmodified, pinned submodule checkout."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import subprocess
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path


def implementation_identity() -> dict:
    """Fingerprint installed result-affecting code, including editable changes."""
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".json"} and path.is_file():
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "package": "alphahebe",
        "version": version("alphahebe"),
        "code_digest": digest.hexdigest(),
        "python": platform.python_version(),
        "dependencies": {
            name: version(name) for name in ("openai", "httpx", "datasets", "scipy", "pyyaml")
        },
    }


def verify_runtime() -> dict[str, str]:
    pin = json.loads(files(__package__).joinpath("pin.json").read_text())
    spec = importlib.util.find_spec("alphadiana")
    if spec is None or spec.origin is None:
        raise RuntimeError("Install the pinned third_party/alphadiana checkout first")
    root = Path(spec.origin).resolve().parent.parent
    if not (root / ".git").exists():
        raise RuntimeError("AlphaDiana must be installed from its pinned Git checkout")
    command = ["git", "-C", str(root)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if actual != pin["commit"]:
        raise RuntimeError("Loaded AlphaDiana does not match the supported submodule pin")
    if subprocess.check_output([*command, "status", "--porcelain", "--untracked-files=all"]):
        raise RuntimeError("AlphaDiana checkout must be clean before execution")
    return {**pin, "package": "alphadiana", "runtime": "alphadiana.engine.runner.Runner"}

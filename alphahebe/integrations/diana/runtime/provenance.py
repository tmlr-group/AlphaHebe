"""Bind execution to measured package bytes and Hebe's trusted Diana pin."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path

from alphacore.identity import measure_package

from alphahebe.runs.provenance import core_identity as _core_identity
from alphahebe.runs.provenance import implementation_identity as hebe_implementation_identity


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def plugin_identity(imports: tuple[str, ...]) -> dict[str, str]:
    """Identify plugin Python code, including sibling modules in its package.

    Non-code resources and remote services remain declared evaluation inputs;
    this does not attest an arbitrary dependency graph or a running model.
    """
    result = {}
    for name in imports:
        if not name or any(not part.isidentifier() for part in name.split(".")):
            raise ValueError("Plugin imports must be Python module names")
        package = name.split(".")[0]
        spec = importlib.util.find_spec(package)
        if spec is None or not spec.origin or spec.origin in {"built-in", "frozen"}:
            raise ValueError(f"Plugin {package} requires an inspectable installed source")
        origin = Path(spec.origin).resolve()
        root = origin.parent
        paths = sorted(root.rglob("*.py")) if spec.submodule_search_locations else [origin]
        digest = hashlib.sha256()
        for path in paths:
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        result[package] = digest.hexdigest()
    return result


def implementation_identity() -> dict:
    """Preserve the evaluation identity, including its selected dependencies."""
    return {
        **hebe_implementation_identity(),
        "dependencies": {
            name: version(name) for name in ("openai", "httpx", "datasets", "scipy", "pyyaml")
        },
    }


def verify_runtime(*, mode: str = "verified") -> dict:
    """Verify a trusted source/wheel, or explicitly measure a development source.

    Snapshot mode never grants protected promotion authority. Neither a wheel's
    version nor its own claimed commit can substitute for Hebe's reviewed anchor.
    """
    if mode not in {"verified", "source_snapshot"}:
        raise ValueError("Diana provenance mode must be verified or source_snapshot")
    pin = json.loads(files("alphahebe.integrations.diana").joinpath("pin.json").read_text())
    spec = importlib.util.find_spec("alphadiana")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "Install the pinned alphadiana package from the approved combination first"
        )
    try:
        measured = measure_package(importlib.import_module("alphadiana"), "alphadiana")
    except (OSError, ValueError, RuntimeError, PackageNotFoundError) as error:
        raise RuntimeError(f"AlphaDiana package provenance failed: {error}") from error
    anchor = json.loads(
        files("alphahebe.integrations.diana").joinpath("provenance-anchor.json").read_text()
    )
    if (
        anchor.get("schema") != "alphahebe.diana-provenance.v1"
        or anchor.get("package") != "alphadiana"
        or anchor.get("commit") != pin["commit"]
    ):
        raise RuntimeError("AlphaDiana trust anchor does not match the approved Diana package pin")
    kind = measured["install_kind"]
    if mode == "source_snapshot":
        if kind != "source":
            raise RuntimeError("Development provenance requires an inspectable source checkout")
    elif kind == "source":
        if measured["revision"] != pin["commit"]:
            raise RuntimeError("Loaded AlphaDiana does not match the approved Diana package pin")
        if measured["dirty"] is not False:
            raise RuntimeError("AlphaDiana checkout must be clean before execution")
        if measured["files"] != anchor["source_files"]:
            raise RuntimeError("AlphaDiana source bytes differ from the trusted pin")
    elif kind == "wheel":
        if not measured["record_verified"] or measured["files"] != anchor["wheel_files"]:
            raise RuntimeError("AlphaDiana wheel bytes differ from the trusted pin")
    else:
        raise RuntimeError("AlphaDiana package has no supported installation identity")
    return {
        **pin,
        "package": "alphadiana",
        "runtime": "alphadiana.workflows.runner.Runner",
        "mode": mode,
        "code_digest": measured["package_sha256"],
        "anchor_digest": _digest(anchor),
        "installation": kind,
        "source": {"commit": measured["revision"], "dirty": measured["dirty"]},
        "core": _core_identity(),
    }

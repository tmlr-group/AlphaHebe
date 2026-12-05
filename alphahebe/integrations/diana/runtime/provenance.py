"""Bind execution to measured package bytes and Hebe's selected Diana approval."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files
from pathlib import Path, PurePosixPath

from alphacore.identity import measure_package

from alphahebe.runs.provenance import core_identity as _core_identity
from alphahebe.runs.provenance import implementation_identity as hebe_implementation_identity

ACTIVE_APPROVAL = "approval-public-48541ff81046.json"
RECOVERY_APPROVAL_ENV = "HEBE_DIANA_RECOVERY_APPROVAL"
_DIANA_REPOSITORY = "https://github.com/tmlr-group/AlphaDiana.git"
_DIANA_REPOSITORIES = {_DIANA_REPOSITORY, "https://github.com/tmlr-group/AlphaDiana.git"}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate approval field: {key}")
        result[key] = value
    return result


def _file_map(value: object) -> bool:
    if not isinstance(value, dict) or "__init__.py" not in value:
        return False
    for name, digest in value.items():
        if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
            return False
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
            return False
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            return False
    return True


def _approved_runtime() -> tuple[dict, dict]:
    """Load one reviewed record; a missing record never selects historical trust."""
    selected = os.environ.get(RECOVERY_APPROVAL_ENV, ACTIVE_APPROVAL)
    if not re.fullmatch(r"approval-[0-9a-z-]+\.json", selected):
        raise RuntimeError("Invalid explicit Diana recovery approval")
    try:
        approval = json.loads(
            files("alphahebe.integrations.diana").joinpath(selected).read_text(),
            object_pairs_hook=_unique_object,
        )
    except (OSError, ValueError) as error:
        raise RuntimeError("AlphaDiana approved runtime record cannot be loaded") from error
    if (
        not isinstance(approval, dict)
        or set(approval) != {"schema", "pin", "anchor"}
        or approval["schema"] != "alphahebe.diana-approval.v1"
    ):
        raise RuntimeError("Invalid AlphaDiana approved runtime record")
    pin, anchor = approval["pin"], approval["anchor"]
    if (
        not isinstance(pin, dict)
        or set(pin) != {"repository", "commit"}
        or pin["repository"] not in _DIANA_REPOSITORIES
        or not isinstance(pin["commit"], str)
        or re.fullmatch(r"[0-9a-f]{40}", pin["commit"]) is None
        or not isinstance(anchor, dict)
        or set(anchor) != {"schema", "package", "commit", "source_files", "wheel_files"}
        or anchor["schema"] != "alphahebe.diana-provenance.v1"
        or anchor["package"] != "alphadiana"
        or anchor["commit"] != pin["commit"]
        or not _file_map(anchor["source_files"])
        or not _file_map(anchor["wheel_files"])
    ):
        raise RuntimeError("AlphaDiana trust anchor does not match the approved Diana package pin")
    return pin, anchor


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
    pin, anchor = _approved_runtime()
    spec = importlib.util.find_spec("alphadiana")
    if spec is None or spec.origin is None:
        raise RuntimeError(
            "Install the pinned alphadiana package from the approved combination first"
        )
    try:
        measured = measure_package(importlib.import_module("alphadiana"), "alphadiana")
    except (OSError, ValueError, RuntimeError, PackageNotFoundError) as error:
        raise RuntimeError(f"AlphaDiana package provenance failed: {error}") from error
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

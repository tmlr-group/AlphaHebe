"""Inspect, export, and prepare linked replays of durable AlphaHebe runs."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.runs.repository import RunRepository


def inspect_run(repository: RunRepository, run_id: str) -> dict[str, Any]:
    """Inspect run records and published layouts without auditing model contents."""

    run = repository.get_run(run_id)
    result = {
        "run": asdict(run),
        "high_water_mark": repository.high_water_mark(run_id),
        "attempts": [asdict(record) for record in repository.list_attempts(run_id)],
        "versions": [asdict(record) for record in repository.list_versions(run_id)],
        "executions": [asdict(record) for record in repository.list_executions(run_id)],
        "promotions": [asdict(record) for record in repository.list_promotions(run_id)],
    }
    model_availability = {}
    for version in repository.list_versions(run_id):
        if version.artifact_kind != "model":
            continue
        try:
            ModelCheckpoint.from_payload(
                repository.load_payload(version.version_id)
            ).resolve_directory()
        except (OSError, ValueError) as exc:
            model_availability[version.version_id] = {"state": "blocked", "detail": str(exc)}
        else:
            model_availability[version.version_id] = {
                "state": "available",
                "detail": "Published checkpoint file layout is available.",
            }
    if model_availability:
        result["model_checkpoint_availability"] = model_availability
    return result


def export_artifact(
    repository: RunRepository,
    version_id: str,
    destination: str | Path,
) -> Path:
    """Atomically export a portable payload and manifest to an unoccupied path."""

    requested = Path(destination)
    target = requested.parent.resolve() / requested.name
    if target.is_symlink() or target.exists():
        raise FileExistsError("artifact export destination must not already exist")
    target.parent.mkdir(parents=True, exist_ok=True)
    version = repository.get_version(version_id)
    payload = repository.load_payload(version_id)
    manifest = {
        "format": "alphahebe-portable-artifact.v1",
        "version": asdict(version),
        "payload": {
            "artifact_kind": payload.artifact_kind,
            "provider": payload.provider,
            "media_type": payload.media_type,
            "schema_version": payload.schema_version,
            "codec": payload.codec,
            "codec_version": payload.codec_version,
            "metadata": dict(payload.metadata),
            "filename": "payload.bin",
        },
    }
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    published = False
    try:
        _durable_write(temporary / "payload.bin", payload.content)
        _durable_write(
            temporary / "manifest.json",
            (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(),
        )
        _fsync_directory(temporary)
        _publish_directory(temporary, target)
        published = True
        _fsync_directory(target.parent)
    finally:
        if not published and temporary.exists():
            for child in temporary.iterdir():
                child.unlink()
            temporary.rmdir()
    return target


def prepare_replay(
    repository: RunRepository,
    execution_id: str,
    *,
    idempotency_key: str,
):  # noqa: ANN201 - public return type is inferred as TrialExecution
    """Create a linked pending execution without overwriting original evidence."""

    original = repository.get_execution(execution_id)
    return repository.begin_execution(
        run_id=original.run_id,
        artifact_version_id=original.artifact_version_id,
        envelope=original.envelope,
        replay_of_execution_id=original.execution_id,
        idempotency_key=idempotency_key,
    )


def _durable_write(path: Path, content: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_directory(staged: Path, target: Path) -> None:
    """Rename a staged sibling only while its destination is unoccupied."""
    unsupported = "filesystem does not support atomic exclusive artifact directory publication"
    libc = ctypes.CDLL(None, use_errno=True)
    source_path, target_path = os.fsencode(staged), os.fsencode(target)
    try:
        if sys.platform == "darwin":
            rename = libc.renamex_np
            rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
            arguments = (source_path, target_path, 0x00000004)  # RENAME_EXCL
        elif sys.platform == "linux":
            rename = libc.renameat2
            rename.argtypes = (
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            )
            arguments = (-100, source_path, -100, target_path, 1)  # AT_FDCWD, RENAME_NOREPLACE
        else:
            raise OSError(errno.ENOTSUP, unsupported, target)
    except AttributeError as exc:
        raise OSError(errno.ENOTSUP, unsupported, target) from exc

    if rename(*arguments) == 0:
        return
    error = ctypes.get_errno()
    if error in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(error, "artifact export destination must not already exist", target)
    if error in {errno.ENOSYS, errno.ENOTSUP, errno.EINVAL}:
        raise OSError(errno.ENOTSUP, unsupported, target)
    raise OSError(error, os.strerror(error), target)


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _cli(argv=None):
    """Forward the legacy command to the Core application."""
    from alphacore_cli.improvement.runs import main

    return main(argv)


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["export_artifact", "inspect_run", "prepare_replay"]

"""Inspect, export, and prepare linked replays of durable AlphaHebe runs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.runs.repository import RunRepository


def inspect_run(repository: RunRepository, run_id: str) -> dict[str, Any]:
    """Return a JSON-shaped inventory with protected evidence references redacted."""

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
            ModelCheckpoint.from_payload(repository.load_payload(version.version_id)).verify()
        except (OSError, ValueError) as exc:
            model_availability[version.version_id] = {"state": "blocked", "detail": str(exc)}
        else:
            model_availability[version.version_id] = {
                "state": "available",
                "detail": "All external checkpoint files match their manifest now.",
            }
    if model_availability:
        result["model_checkpoint_availability"] = model_availability
    return result


def export_artifact(
    repository: RunRepository,
    version_id: str,
    destination: str | Path,
) -> Path:
    """Atomically export one portable provider-native payload and public manifest."""

    target = Path(destination).resolve()
    if target.exists():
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
    try:
        _durable_write(temporary / "payload.bin", payload.content)
        _durable_write(
            temporary / "manifest.json",
            (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(),
        )
        os.replace(temporary, target)
        _fsync_directory(target.parent)
    finally:
        if temporary.exists():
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


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("run_id")
    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("version_id")
    export_parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    repository = RunRepository(args.repository)
    if args.command == "inspect":
        print(json.dumps(inspect_run(repository, args.run_id), ensure_ascii=False, indent=2))
    else:
        path = export_artifact(repository, args.version_id, args.destination)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["export_artifact", "inspect_run", "prepare_replay"]

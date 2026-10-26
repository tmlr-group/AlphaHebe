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
    parser.add_argument(
        "--protected-token-env",
        help="Explicit environment variable for protected measurement access; never a token value",
    )
    history_parser = subparsers.add_parser(
        "history", help="Joined candidate/version/performance view"
    )
    history_parser.add_argument("run_id")
    history_parser.add_argument("--content", action="store_true")
    versions_parser = subparsers.add_parser("versions")
    versions_parser.add_argument("run_id")
    version_parser = subparsers.add_parser("version")
    version_parser.add_argument("version_id")
    diff_parser = subparsers.add_parser("diff")
    diff_parser.add_argument("before_version_id")
    diff_parser.add_argument("after_version_id")
    for name in ("measurements", "performance"):
        command = subparsers.add_parser(name)
        command.add_argument("run_id")
        command.add_argument("--scope", required=name == "performance")
        if name == "performance":
            command.add_argument(
                "--direction", choices=("maximize", "minimize"), default="maximize"
            )
    materialize_parser = subparsers.add_parser("materialize")
    materialize_parser.add_argument("version_id")
    materialize_parser.add_argument("destination", type=Path)
    restore_parser = subparsers.add_parser("restore")
    restore_parser.add_argument("run_id")
    restore_parser.add_argument("version_id")
    restore_parser.add_argument("destination", type=Path)
    restore_parser.add_argument("--expected-version", required=True)
    restore_parser.add_argument("--reason", required=True)
    restore_parser.add_argument("--key", required=True)
    select_parser = subparsers.add_parser("select", help="Record artifact choice, not deployment")
    select_parser.add_argument("run_id")
    select_parser.add_argument("version_id")
    select_parser.add_argument("--expected-version", required=True)
    select_parser.add_argument("--reason", required=True)
    select_parser.add_argument("--key", required=True)
    fork_parser = subparsers.add_parser("fork", help="Create a new baseline from exact old content")
    fork_parser.add_argument("version_id")
    fork_parser.add_argument("new_run_id")
    fork_parser.add_argument("--reason", required=True)
    fork_parser.add_argument("--key", required=True)
    fork_parser.add_argument("--manifest", type=Path)
    args = parser.parse_args(argv)
    access_token = None
    if args.protected_token_env:
        access_token = os.environ.get(args.protected_token_env)
        if not access_token:
            parser.error("The explicitly named protected-token environment variable is unset")
    repository = RunRepository(args.repository)
    from alphahebe.runs.history import RunHistory
    from alphahebe.runs.restoration import fork_version, materialize_version, restore_version

    history = RunHistory(repository)
    if args.command == "inspect":
        result = inspect_run(repository, args.run_id)
    elif args.command == "export":
        print(export_artifact(repository, args.version_id, args.destination))
        return 0
    elif args.command == "history":
        result = history.inspect(
            args.run_id, include_content=args.content, access_token=access_token
        )
    elif args.command == "versions":
        result = history.inspect(args.run_id)["versions"]
    elif args.command == "version":
        result = history.version(args.version_id)
    elif args.command == "diff":
        result = history.diff(args.before_version_id, args.after_version_id)
    elif args.command in {"measurements", "performance"}:
        result = getattr(history, args.command)(
            args.run_id,
            scope=args.scope,
            access_token=access_token,
            **({"direction": args.direction} if args.command == "performance" else {}),
        )
    elif args.command == "materialize":
        print(materialize_version(repository, args.version_id, args.destination))
        return 0
    elif args.command == "restore":
        result = restore_version(
            repository,
            run_id=args.run_id,
            version_id=args.version_id,
            destination=args.destination,
            expected_previous_version_id=args.expected_version,
            reason=args.reason,
            idempotency_key=args.key,
        )
    elif args.command == "select":
        result = repository.record_selection(
            run_id=args.run_id,
            selected_version_id=args.version_id,
            expected_previous_version_id=args.expected_version,
            reason=args.reason,
            idempotency_key=args.key,
            metadata={"kind": "manual-artifact-choice"},
        )
    else:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else None
        result = asdict(
            fork_version(
                repository,
                args.version_id,
                new_run_id=args.new_run_id,
                manifest=manifest,
                reason=args.reason,
                idempotency_key=args.key,
            )
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["export_artifact", "inspect_run", "prepare_replay"]

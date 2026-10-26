"""Verified historical materialization, recoverable replacement, and run branching.

RunRepository remains authoritative. The small manifest beside exported files is
a checked projection, never a second candidate, score, or selection registry.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts import ArtifactPayload, ArtifactVersion
from alphahebe.runs.repository import (
    IdempotencyConflict,
    IntegrityError,
    RepositoryError,
    RunRepository,
)

_MARKER = ".alphahebe-version.json"
_FORMAT = "alphahebe-materialized-version.v1"


@dataclass(frozen=True)
class MaterializedFile:
    """One regular file returned by an explicitly supplied payload adapter."""

    content: bytes
    mode: int = 0o644

    def __post_init__(self) -> None:
        if not isinstance(self.content, bytes):
            raise TypeError("materialized content must be bytes")
        if type(self.mode) is not int or self.mode not in {0o644, 0o755}:
            raise ValueError("materialized mode must be 0644 or 0755")


class PayloadMaterializer(Protocol):
    """Provider-owned reversible mapping of a complete payload to regular files."""

    def __call__(self, payload: ArtifactPayload) -> Mapping[str, MaterializedFile]: ...

    def encode(self, files: Mapping[str, MaterializedFile]) -> ArtifactPayload:
        """Reconstruct exact payload identity and bytes from exported files."""
        ...


def _relative_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError("materialized file names must be nonempty POSIX relative paths")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in {"", ".", "..", ".git"} for part in name.split("/")):
        raise ValueError("materialized path is absolute, reserved, or escapes its root")
    if name == _MARKER or name.startswith(_MARKER + "/"):
        raise ValueError("materialized path collides with the version manifest")
    return name


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate source-tree JSON field")
        result[key] = value
    return result


def _default_files(payload: ArtifactPayload) -> dict[str, MaterializedFile]:
    if payload.codec != "alphahebe-source-tree-json":
        return {"payload.bin": MaterializedFile(payload.content)}
    identity = (
        payload.artifact_kind,
        payload.provider,
        payload.schema_version,
        payload.codec_version,
    )
    if identity != ("source", "git", "alphahebe.source-tree.v1", "1"):
        raise ValueError("unsupported source-tree payload identity")
    try:
        document = json.loads(payload.content, object_pairs_hook=_unique_json)
        revision, files, modes = document["revision"], document["files"], document["modes"]
        if (
            not isinstance(revision, str)
            or len(revision) != 40
            or any(value not in "0123456789abcdef" for value in revision)
        ):
            raise ValueError("source-tree revision must be an exact lowercase Git commit")
        if not isinstance(files, dict) or not isinstance(modes, dict):
            raise ValueError("source-tree files and modes must match")
        if not modes:
            modes = dict.fromkeys(files, "100644")
        if set(files) != set(modes):
            raise ValueError("source-tree files and modes must match")
        if payload.metadata.get("revision", revision) != revision:
            raise ValueError("source-tree revision metadata differs from its content")
        result = {}
        for name, encoded in files.items():
            if modes[name] not in {"100644", "100755"} or not isinstance(encoded, str):
                raise ValueError("invalid source-tree file or mode")
            result[_relative_name(name)] = MaterializedFile(
                base64.b64decode(encoded, validate=True),
                0o755 if modes[name] == "100755" else 0o644,
            )
        return result
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid source-tree payload: {exc}") from exc


def _files(payload: ArtifactPayload, materializer: PayloadMaterializer | None):
    values = materializer(payload) if materializer is not None else _default_files(payload)
    if not isinstance(values, Mapping):
        raise TypeError("payload materializer must return a file mapping")
    result = {}
    for name, value in values.items():
        name = _relative_name(name)
        if not isinstance(value, MaterializedFile):
            raise TypeError("payload materializer values must be MaterializedFile records")
        result[name] = value
    names = set(result)
    for name in names:
        if any(parent.as_posix() in names for parent in PurePosixPath(name).parents):
            raise ValueError("materialized file is also another file's parent directory")
    if materializer is not None:
        encode = getattr(materializer, "encode", None)
        if not callable(encode):
            raise TypeError("custom payload materializers require an encode roundtrip")
        restored = encode(result)
        if not isinstance(restored, ArtifactPayload) or restored != payload:
            raise IntegrityError("custom materializer does not preserve the complete payload")
    return result


def payload_entries(payload: ArtifactPayload) -> dict[str, MaterializedFile]:
    """Return one validated projection including executable-mode identity."""
    return _files(payload, None)


def payload_files(payload: ArtifactPayload) -> dict[str, bytes]:
    """Project canonical source files, or preserve an unknown codec as payload.bin."""

    return {name: item.content for name, item in _files(payload, None).items()}


def _manifest(version: ArtifactVersion, files: Mapping[str, MaterializedFile]):
    return {
        "format": _FORMAT,
        "version_id": version.version_id,
        "artifact_digest": version.artifact_digest,
        "files": {
            name: {"sha256": hashlib.sha256(item.content).hexdigest(), "mode": item.mode}
            for name, item in sorted(files.items())
        },
    }


def _destination(repository: RunRepository, destination: str | Path) -> Path:
    if isinstance(destination, str) and not destination.strip():
        raise ValueError("destination must be nonempty")
    raw = Path(destination).expanduser().absolute()
    if ".." in raw.parts:
        raise ValueError("destination must not contain parent traversal")
    if any(path.is_symlink() for path in (raw, *raw.parents)):
        raise ValueError("destination must not contain symlink components")
    target = raw.resolve()
    if target == Path(target.anchor) or target == Path.home().resolve():
        raise ValueError("destination must be a dedicated artifact directory")
    if (
        target == repository.root
        or target in repository.root.parents
        or repository.root in target.parents
    ):
        raise ValueError("destination must be separate from the run repository")
    if any((parent / ".git").exists() for parent in (target, *target.parents)):
        raise ValueError("destination must not be inside an active Git checkout")
    return target


@contextmanager
def _writer(repository: RunRepository, target: Path):
    try:
        import fcntl
    except ImportError as exc:
        raise NotImplementedError("Artifact materialization requires POSIX file locks") from exc

    lock_root = repository.root / "materialization-locks"
    lock_root.mkdir(exist_ok=True, mode=0o700)
    lock_path = lock_root / (hashlib.sha256(str(target).encode()).hexdigest() + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_tree(stage: Path, files, manifest) -> None:
    for relative, item in files.items():
        path = stage / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, item.mode)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(item.content)
            stream.flush()
            os.fchmod(stream.fileno(), item.mode)
            os.fsync(stream.fileno())
    write_json(stage / _MARKER, manifest)
    for directory, _, _ in os.walk(stage, topdown=False):
        _fsync_directory(Path(directory))


def _verify_tree(target: Path, files, manifest) -> None:
    if not target.is_dir() or target.is_symlink():
        raise IntegrityError("materialized target must be a real directory")
    if any(path.is_symlink() for path in target.rglob("*")):
        raise IntegrityError("materialized target contains a symlink")
    found = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
    if found != set(files) | {_MARKER}:
        raise IntegrityError("materialized target has missing or extra files")
    if json.loads((target / _MARKER).read_bytes()) != manifest:
        raise IntegrityError("materialized target version manifest differs")
    for name, item in files.items():
        path = target / name
        if path.read_bytes() != item.content or stat.S_IMODE(path.stat().st_mode) != item.mode:
            raise IntegrityError(f"materialized file differs from its retained version: {name}")


def materialize_version(
    repository: RunRepository,
    version_id: str,
    destination: str | Path,
    *,
    materializer: PayloadMaterializer | None = None,
) -> Path:
    """Export complete retained content into a new directory, without evaluating."""

    version = repository.get_version(version_id)
    files = _files(repository.load_payload(version_id), materializer)
    manifest = _manifest(version, files)
    target = _destination(repository, destination)
    with _writer(repository, target):
        if target.exists():
            raise FileExistsError("materialization destination must not already exist")
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.stage-", dir=target.parent))
        try:
            _write_tree(stage, files, manifest)
            _verify_tree(stage, files, manifest)
            if target.exists() or target.is_symlink():
                raise FileExistsError("materialization destination appeared during export")
            os.replace(stage, target)
            _fsync_directory(target.parent)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return target


def _restore_record(repository, run_id, restore_id):
    for selection in reversed(repository.list_selections(run_id)):
        if selection["metadata"].get("restore_id") == restore_id:
            return selection
    return None


def restore_version(
    repository: RunRepository,
    *,
    run_id: str,
    version_id: str,
    destination: str | Path,
    expected_previous_version_id: str,
    reason: str,
    idempotency_key: str,
    materializer: PayloadMaterializer | None = None,
) -> dict[str, Any]:
    """Replace an owned materialization and record the switch only after success.

    Completed identical retries do not move files or repeat measurements. An
    interrupted intent without a final receipt fails closed; its unique backup
    and staged files remain available for explicit operator reconciliation.
    """

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("restore reason must be nonempty")
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("restore idempotency key must be nonempty")
    version = repository.get_version(version_id)
    previous = repository.get_version(expected_previous_version_id)
    if version.run_id != run_id or previous.run_id != run_id:
        raise ValueError("restore versions must belong to the selected run")
    files = _files(repository.load_payload(version_id), materializer)
    previous_files = _files(repository.load_payload(previous.version_id), materializer)
    manifest, previous_manifest = _manifest(version, files), _manifest(previous, previous_files)
    target = _destination(repository, destination)
    restore_id = digest({"run_id": run_id, "idempotency_key": idempotency_key})[:24]
    stage = target.with_name(f".{target.name}.restore-{restore_id}")
    backup = target.with_name(f".{target.name}.backup-{restore_id}")
    request = {
        "version_id": version_id,
        "previous_version_id": expected_previous_version_id,
        "destination": str(target),
        "reason": reason,
        "materialization": manifest,
    }
    metadata = {
        "operation": "restore",
        "restore_id": restore_id,
        "request": request,
        "backup": str(backup),
        "stage": str(stage),
    }
    with _writer(repository, target):
        existing = _restore_record(repository, run_id, restore_id)
        if existing is not None:
            if existing["metadata"].get("request") != request:
                raise IdempotencyConflict("restore key was already used for another request")
            if existing["status"] != "complete":
                raise RepositoryError(
                    "previous restore failed; inspect its record and use a new key"
                )
            if repository.current_version(run_id) != version_id:
                raise RepositoryError("completed restore was superseded by a later selection")
            _verify_tree(target, files, manifest)
            return existing
        intents = [
            attempt
            for attempt in repository.list_attempts(run_id)
            if attempt.method_id == "history.restore" and attempt.method_candidate_id == restore_id
        ]
        if intents:
            if dict(intents[0].proposal) != request:
                raise IdempotencyConflict("restore key was already used for another request")
            raise RepositoryError(f"unfinished restore intent; inspect retained backup {backup}")
        repository.record_attempt(
            run_id=run_id,
            method_id="history.restore",
            status="proposed",
            parent_version_ids=(expected_previous_version_id,),
            proposal=request,
            diagnostics={"backup": str(backup), "stage": str(stage)},
            method_candidate_id=restore_id,
            idempotency_key=f"restore:{idempotency_key}:intent",
        )
        backup_moved = new_moved = False
        try:
            if repository.current_version(run_id) != expected_previous_version_id:
                raise RepositoryError("current selected version differs from the expected version")
            _verify_tree(target, previous_files, previous_manifest)
            if stage.exists() or stage.is_symlink() or backup.exists() or backup.is_symlink():
                raise FileExistsError("restore staging or backup path already exists")
            stage.mkdir(mode=0o700)
            _write_tree(stage, files, manifest)
            _verify_tree(stage, files, manifest)
            os.replace(target, backup)
            backup_moved = True
            _fsync_directory(target.parent)
            os.replace(stage, target)
            new_moved = True
            _fsync_directory(target.parent)
            return repository.record_selection(
                run_id=run_id,
                selected_version_id=version_id,
                expected_previous_version_id=expected_previous_version_id,
                reason=reason,
                metadata=metadata,
                idempotency_key=f"restore:{idempotency_key}:complete",
            )
        except BaseException as error:
            # A committed selection with a lost acknowledgement must not be undone.
            committed = _restore_record(repository, run_id, restore_id)
            if committed is not None and committed["status"] == "complete":
                _verify_tree(target, files, manifest)
                return committed
            rollback_error = None
            try:
                if backup_moved:
                    if new_moved:
                        os.replace(target, stage)
                    os.replace(backup, target)
                    _fsync_directory(target.parent)
            except BaseException as exc:
                rollback_error = exc
            repository.record_selection(
                run_id=run_id,
                selected_version_id=version_id,
                expected_previous_version_id=expected_previous_version_id,
                reason=reason,
                status="failed",
                metadata={
                    **metadata,
                    "error_type": type(error).__name__,
                    "rollback_error_type": type(rollback_error).__name__
                    if rollback_error
                    else None,
                },
                idempotency_key=f"restore:{idempotency_key}:failed",
            )
            if rollback_error is not None:
                raise RepositoryError(
                    f"restore rollback incomplete; retained backup {backup}"
                ) from rollback_error
            raise


def fork_version(
    repository: RunRepository,
    version_id: str,
    *,
    new_run_id: str,
    reason: str,
    idempotency_key: str,
    manifest: Mapping[str, Any] | None = None,
) -> ArtifactVersion:
    """Start an independent run at exact historical bytes, without copying scores."""

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("fork reason must be nonempty")
    if not isinstance(idempotency_key, str) or not idempotency_key.strip():
        raise ValueError("fork idempotency key must be nonempty")
    origin = repository.get_version(version_id)
    if new_run_id == origin.run_id:
        raise ValueError("fork must create a different run")
    payload = repository.load_payload(version_id)
    linkage = {
        "run_id": origin.run_id,
        "version_id": version_id,
        "artifact_digest": origin.artifact_digest,
        "reason": reason,
    }
    values = dict(manifest or {})
    if "fork" in values:
        raise ValueError("fork provenance is owned by the repository operation")
    values["fork"] = linkage
    repository.create_run(new_run_id, values, idempotency_key=f"fork:{idempotency_key}:run")
    attempt = repository.record_attempt(
        run_id=new_run_id,
        method_id="history.fork",
        status="materialized",
        proposal={"operation": "fork", "origin": linkage},
        idempotency_key=f"fork:{idempotency_key}:attempt",
    )
    return repository.commit_artifact(
        run_id=new_run_id,
        attempt_id=attempt.attempt_id,
        payload=payload,
        mutation={"kind": "fork", "origin": linkage},
        idempotency_key=f"fork:{idempotency_key}:version",
    )


__all__ = [
    "MaterializedFile",
    "PayloadMaterializer",
    "fork_version",
    "materialize_version",
    "payload_entries",
    "payload_files",
    "restore_version",
]

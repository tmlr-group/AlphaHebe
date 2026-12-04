"""Export retained model files, not merely references to an external checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

from alphahebe.artifacts import ArtifactPayload
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.runs.operations import export_artifact
from alphahebe.runs.repository import RunRepository


def export_model(repository: RunRepository, version_id: str, destination: str | Path) -> Path:
    checkpoint = ModelCheckpoint.from_payload(repository.load_payload(version_id))
    source = checkpoint.verify()
    target = Path(destination).absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError("model export destination must be new")
    if target.resolve().is_relative_to(source.resolve()):
        raise ValueError("model export must not modify its original checkpoint")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".model-export-", dir=target.parent) as stage:
        bundle = export_artifact(repository, version_id, Path(stage) / "bundle")
        shutil.copytree(source, bundle / "checkpoint")
        checkpoint.verify()
        checkpoint.verify(bundle / "checkpoint")
        # Artifact payload remains byte-identical; checkpoint/ is its explicitly
        # relocated storage location, not a new optimized model version.
        (bundle / "model-location.json").write_text(
            json.dumps(
                {
                    "schema": "alphahebe.model-export.v1",
                    "version_id": version_id,
                    "checkpoint": "checkpoint",
                }
            )
        )
        os.rename(bundle, target)
    return target


def load_exported_model(directory: str | Path) -> ModelCheckpoint:
    checkpoint = _read_exported_model(directory)
    checkpoint.verify()
    return checkpoint


def resolve_exported_model(directory: str | Path) -> ModelCheckpoint:
    """Resolve an owned export publication without hashing model weights."""
    checkpoint = _read_exported_model(directory)
    checkpoint.resolve_directory()
    return checkpoint


def _read_exported_model(directory: str | Path) -> ModelCheckpoint:
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    location = json.loads((root / "model-location.json").read_text())
    if location != {
        "schema": "alphahebe.model-export.v1",
        "version_id": manifest["version"]["version_id"],
        "checkpoint": "checkpoint",
    }:
        raise ValueError("invalid model export location record")
    fields = dict(manifest["payload"])
    if fields.pop("filename") != "payload.bin":
        raise ValueError("invalid model payload filename")
    content = (root / "payload.bin").read_bytes()
    if hashlib.sha256(content).hexdigest() != manifest["version"]["artifact_digest"]:
        raise ValueError("exported model payload differs from its committed version")
    checkpoint = ModelCheckpoint.from_payload(ArtifactPayload(content=content, **fields))
    return replace(checkpoint, directory=str((root / "checkpoint").absolute()))

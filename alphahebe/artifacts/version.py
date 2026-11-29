"""Provider-neutral identity and mutation records shared by artifact kinds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from alphahebe._internal.immutable import freeze_mapping

ARTIFACT_VERSION_SCHEMA = "alphahebe.artifact-version.v2"


@dataclass(frozen=True, slots=True)
class ArtifactVersion:
    """Immutable identity, lineage, and reconstructible provider-native payload."""

    version_id: str
    parent_version_id: str | None
    artifact_ref: str
    artifact_digest: str
    parent_version_ids: tuple[str, ...] = ()
    run_id: str | None = None
    proposal_attempt_id: str | None = None
    artifact_kind: str | None = None
    provider: str | None = None
    media_type: str | None = None
    schema_version: str = ARTIFACT_VERSION_SCHEMA
    codec: str | None = None
    codec_version: str | None = None
    mutation: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for name in ("version_id", "artifact_ref", "artifact_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if self.parent_version_id is not None and (
            not isinstance(self.parent_version_id, str) or not self.parent_version_id.strip()
        ):
            raise ValueError("parent_version_id must be None or non-empty")
        if self.parent_version_id == self.version_id:
            raise ValueError("an artifact version cannot be its own parent")
        parents = self.parent_version_ids
        if not parents and self.parent_version_id is not None:
            parents = (self.parent_version_id,)
            object.__setattr__(self, "parent_version_ids", parents)
        if self.parent_version_id is None and parents:
            object.__setattr__(self, "parent_version_id", parents[0])
        if any(not isinstance(parent, str) or not parent.strip() for parent in parents):
            raise ValueError("parent_version_ids must contain non-empty strings")
        if len(set(parents)) != len(parents):
            raise ValueError("parent_version_ids must not contain duplicates")
        if self.version_id in parents:
            raise ValueError("an artifact version cannot be its own parent")
        if self.parent_version_id is not None and parents[0] != self.parent_version_id:
            raise ValueError("parent_version_id must be the first parent_version_ids entry")
        for name in (
            "run_id",
            "proposal_attempt_id",
            "artifact_kind",
            "provider",
            "media_type",
            "codec",
            "codec_version",
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or non-empty")
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be non-empty")
        if not isinstance(self.mutation, Mapping):
            raise TypeError("mutation must be a mapping")
        object.__setattr__(self, "mutation", freeze_mapping(self.mutation))


@dataclass(frozen=True, slots=True)
class ArtifactMutation:
    """One provider-classified semantic change to a serialized artifact."""

    kind: str
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise ValueError("kind must be non-empty")
        if not self.paths or any(not isinstance(path, str) or not path for path in self.paths):
            raise ValueError("paths must contain non-empty strings")


__all__ = ["ARTIFACT_VERSION_SCHEMA", "ArtifactMutation", "ArtifactVersion"]

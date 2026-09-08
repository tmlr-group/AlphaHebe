"""Complete provider-native payloads stored by AlphaHebe."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from alphahebe._internal.immutable import freeze_mapping


@dataclass(frozen=True, slots=True)
class ArtifactPayload:
    """Bytes plus the target-owned identity needed to decode them later."""

    content: bytes
    artifact_kind: str
    provider: str
    media_type: str
    schema_version: str
    codec: str
    codec_version: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.content, bytes):
            raise TypeError("content must be bytes")
        for name in (
            "artifact_kind",
            "provider",
            "media_type",
            "schema_version",
            "codec",
            "codec_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


__all__ = ["ArtifactPayload"]

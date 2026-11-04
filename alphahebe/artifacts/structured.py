"""Bounded mutation logic shared by target-owned structured-config codecs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from alphahebe.artifacts import ArtifactPayload

NativeConfigT = TypeVar("NativeConfigT")


@dataclass(frozen=True, slots=True)
class ConfigSelector:
    """One stable target-native field or key path."""

    path: tuple[str | int, ...]

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("selector path must not be empty")
        for part in self.path:
            if isinstance(part, bool) or not isinstance(part, (str, int)):
                raise TypeError("selector path components must be strings or integers")
            if isinstance(part, str) and not part:
                raise ValueError("selector string components must be non-empty")
            if isinstance(part, int) and part < 0:
                raise ValueError("selector indexes must be non-negative")

    @property
    def label(self) -> str:
        return "/".join(str(part) for part in self.path)


@dataclass(frozen=True, slots=True)
class StructuredMutation:
    """Replace one allowlisted value after verifying its canonical preimage."""

    selector: ConfigSelector
    before_digest: str
    value: object

    def __post_init__(self) -> None:
        if len(self.before_digest) != 64 or any(
            character not in "0123456789abcdef" for character in self.before_digest
        ):
            raise ValueError("before_digest must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class StructuredMutationPolicy:
    """Finite set of target-approved mutable selectors."""

    allowed_selectors: frozenset[ConfigSelector]

    def __post_init__(self) -> None:
        if not self.allowed_selectors:
            raise ValueError("allowed_selectors must not be empty")


class StructuredConfigCodec(Protocol[NativeConfigT]):
    """Target-owned native codec and selector implementation."""

    @property
    def integration_id(self) -> str: ...

    def load(self, source: object) -> NativeConfigT: ...

    def dump(self, config: NativeConfigT) -> ArtifactPayload: ...

    def read(self, config: NativeConfigT, selector: ConfigSelector) -> object: ...

    def replace(
        self,
        config: NativeConfigT,
        selector: ConfigSelector,
        value: object,
    ) -> NativeConfigT: ...

    def validate(self, config: NativeConfigT) -> None: ...


class BoundedStructuredConfigMaterializer(Generic[NativeConfigT]):
    """Apply one preimage-checked mutation through a target-owned codec."""

    def __init__(self, codec: StructuredConfigCodec[NativeConfigT]) -> None:
        self._codec = codec

    @property
    def integration_id(self) -> str:
        return self._codec.integration_id

    def load(self, source: object) -> NativeConfigT:
        return self._codec.load(source)

    def project(
        self,
        config: NativeConfigT,
        selectors: Sequence[ConfigSelector] = (),
    ) -> dict[str, object]:
        return {selector.label: self._codec.read(config, selector) for selector in selectors}

    def materialize(
        self,
        parent: NativeConfigT,
        proposal: StructuredMutation,
        policy: StructuredMutationPolicy,
    ) -> NativeConfigT:
        if proposal.selector not in policy.allowed_selectors:
            raise PermissionError(f"selector {proposal.selector.label!r} is not mutable")
        current = self._codec.read(parent, proposal.selector)
        if structured_value_digest(current) != proposal.before_digest:
            raise ValueError(f"selector {proposal.selector.label!r} has a stale preimage")
        return self._codec.replace(parent, proposal.selector, proposal.value)

    def validate(self, config: NativeConfigT) -> None:
        self._codec.validate(config)

    def dump(self, config: NativeConfigT) -> ArtifactPayload:
        return self._codec.dump(config)


def structured_value_digest(value: object) -> str:
    """Hash one finite JSON value for portable preimage validation."""

    try:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise TypeError("structured selector values must be finite JSON data") from exc
    return hashlib.sha256(serialized.encode()).hexdigest()


def replace_mapping_path(
    config: Mapping[str, object],
    selector: ConfigSelector,
    value: object,
) -> dict[str, object]:
    """Return an isolated mapping/list tree with one selected value replaced."""

    root = _json_copy(config)
    cursor: object = root
    for part in selector.path[:-1]:
        cursor = _descend(cursor, part)
    final = selector.path[-1]
    if isinstance(cursor, dict) and isinstance(final, str):
        if final not in cursor:
            raise KeyError(f"unknown selector {selector.label!r}")
        cursor[final] = _json_copy(value)
    elif isinstance(cursor, list) and isinstance(final, int):
        try:
            cursor[final] = _json_copy(value)
        except IndexError as exc:
            raise KeyError(f"unknown selector {selector.label!r}") from exc
    else:
        raise KeyError(f"selector {selector.label!r} does not match the config shape")
    if not isinstance(root, dict):
        raise TypeError("config root must be a mapping")
    return root


def read_mapping_path(config: Mapping[str, object], selector: ConfigSelector) -> object:
    """Read one exact selector from a mapping/list tree."""

    cursor: object = config
    for part in selector.path:
        cursor = _descend(cursor, part)
    return cursor


def _descend(value: object, part: str | int) -> object:
    if isinstance(value, Mapping) and isinstance(part, str):
        if part not in value:
            raise KeyError(part)
        return value[part]
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and isinstance(part, int)
    ):
        try:
            return value[part]
        except IndexError as exc:
            raise KeyError(part) from exc
    raise KeyError(part)


def _json_copy(value: object) -> object:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise TypeError("structured configurations must contain finite JSON data") from exc


__all__ = [
    "BoundedStructuredConfigMaterializer",
    "ConfigSelector",
    "StructuredConfigCodec",
    "StructuredMutation",
    "StructuredMutationPolicy",
    "read_mapping_path",
    "replace_mapping_path",
    "structured_value_digest",
]

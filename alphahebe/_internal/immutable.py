"""Small deeply immutable containers that remain dataclass/JSON friendly."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any


class FrozenMapping(Mapping[str, Any]):
    """Read-only mapping whose deepcopy is a plain serializable dictionary."""

    def __init__(self, value: Mapping[str, Any]) -> None:
        if any(not isinstance(key, str) for key in value):
            raise TypeError("immutable mapping keys must be strings")
        self._data = MappingProxyType({key: _freeze(item) for key, item in value.items()})

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __deepcopy__(self, memo: dict[int, object]) -> dict[str, Any]:
        return copy.deepcopy(dict(self._data), memo)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Mapping) and dict(self) == dict(other)

    def __repr__(self) -> str:
        return repr(dict(self._data))


def freeze_mapping(value: Mapping[str, Any]) -> FrozenMapping:
    if not isinstance(value, Mapping):
        raise TypeError("value must be a mapping")
    return FrozenMapping(value)


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return FrozenMapping(value)
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(item) for item in value)
    return value


__all__ = ["FrozenMapping", "freeze_mapping"]

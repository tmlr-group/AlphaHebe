"""Byte-stable JSON used by durable state and model-facing tool results."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable


def _scalar_key(value: object) -> str:
    """Apply JSON object-key conversion before lexical ordering."""
    if isinstance(value, str):
        return value
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Out of range float values are not JSON compliant")
        return _float(value)
    raise TypeError(f"JSON object keys must be scalar, not {type(value).__name__}")


def _float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("Out of range float values are not JSON compliant")
    # Seventeen significant digits round-trip every IEEE-754 binary64 value.
    # A decimal marker keeps the representation fixed instead of switching to
    # integer syntax when a float happens to be integral.
    rendered = format(value, ".17g")
    if "." not in rendered and "e" not in rendered and "E" not in rendered:
        rendered += ".0"
    return rendered


def dumps(value: object, *, preserve_key_order_for: Iterable[dict] = ()) -> str:
    """Encode JSON with sorted keys and fixed float formatting.

    External transports can keep insertion order for explicitly selected objects.
    """
    ordered_objects = {id(item) for item in preserve_key_order_for}
    active: set[int] = set()
    chunks: list[str] = []

    def encode(item: object) -> None:
        if item is None:
            chunks.append("null")
        elif item is True:
            chunks.append("true")
        elif item is False:
            chunks.append("false")
        elif isinstance(item, str):
            chunks.append(json.dumps(item, ensure_ascii=True))
        elif isinstance(item, int):
            chunks.append(str(item))
        elif isinstance(item, float):
            chunks.append(_float(item))
        elif isinstance(item, (list, tuple)):
            identity = id(item)
            if identity in active:
                raise ValueError("Circular reference detected")
            active.add(identity)
            try:
                chunks.append("[")
                for index, child in enumerate(item):
                    if index:
                        chunks.append(",")
                    encode(child)
                chunks.append("]")
            finally:
                active.remove(identity)
        elif isinstance(item, dict):
            identity = id(item)
            if identity in active:
                raise ValueError("Circular reference detected")
            active.add(identity)
            try:
                converted = [(_scalar_key(key), child) for key, child in item.items()]
                if identity not in ordered_objects:
                    converted.sort(key=lambda pair: pair[0])
                keys = [key for key, _child in converted]
                if len(set(keys)) != len(keys):
                    raise ValueError("JSON object keys collide after conversion")
                chunks.append("{")
                for index, (key, child) in enumerate(converted):
                    if index:
                        chunks.append(",")
                    chunks.append(json.dumps(key, ensure_ascii=True))
                    chunks.append(":")
                    encode(child)
                chunks.append("}")
            finally:
                active.remove(identity)
        else:
            raise TypeError(f"Object of type {type(item).__name__} is not JSON serializable")

    encode(value)
    return "".join(chunks)


def loads(text: str | bytes | bytearray) -> object:
    """Parse canonical JSON without accepting non-standard constants."""

    def reject_constant(value: str) -> None:
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(text, parse_constant=reject_constant)


def normalize(value: object) -> object:
    """Round-trip a value through the canonical wire representation."""
    return loads(dumps(value))


def bytes(value: object) -> bytes:
    """Return canonical UTF-8 bytes."""
    return dumps(value).encode("utf-8")

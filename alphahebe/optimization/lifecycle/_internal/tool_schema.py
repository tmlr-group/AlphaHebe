"""Shared JSON tool schemas and finite numeric validation."""

import math

_TEXT = {"type": "string", "minLength": 1}


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite numeric data")
    return float(value)

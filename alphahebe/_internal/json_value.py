"""Exact JSON value comparison, separate from serialized identity hashes."""

import json


def same_json(left: object, right: object) -> bool:
    """Compare JSON types while accepting exact cross-runtime numeric values.

    JavaScript serializes 1.0 as 1. They are the same JSON number, unlike true
    and 1. Validate JSON on entry and never use approximate float equality.
    """

    def equal(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
        return a == b

    return equal(
        json.loads(json.dumps(left, allow_nan=False)),
        json.loads(json.dumps(right, allow_nan=False)),
    )

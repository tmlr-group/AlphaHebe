"""Preserve exactly one tokenizer-produced native prompt sequence."""

from collections.abc import Mapping


def prompt_token_ids(value):
    """Unwrap native tokenizer output without decoding or re-tokenizing."""
    if isinstance(value, Mapping):
        value = value.get("input_ids")
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(type(token) is not int or token < 0 for token in value)
    ):
        raise ValueError("chat template must return exactly one nonempty native token-ID sequence")
    return list(value)

"""Load Diana's optional, versioned native-harness operations."""

from __future__ import annotations


def native_harness():
    """Refuse an incompatible provider before native operations have side effects."""
    try:
        from alphadiana.harness import native
    except ImportError as error:
        raise RuntimeError(
            "Install the approved alphahebe[diana] package combination for native harnesses"
        ) from error
    if getattr(native, "NATIVE_HARNESS_API_VERSION", None) != 1:
        raise RuntimeError("AlphaHebe requires Diana native-harness API version 1")
    return native

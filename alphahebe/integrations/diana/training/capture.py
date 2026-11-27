"""Load Diana's optional native capture reader without owning its wire format."""

from __future__ import annotations


def native_capture_type():
    """Require the public parser before dispatch or native-record projection."""
    try:
        from alphadiana.harness import capture
    except ImportError as error:
        raise RuntimeError(
            "Install the approved alphahebe[diana] combination for native capture"
        ) from error
    version = getattr(capture, "NATIVE_CAPTURE_API_VERSION", None)
    if type(version) is not int or version != 1:
        raise RuntimeError("AlphaHebe requires Diana native-capture API version 1")
    return capture.TrainingCapture

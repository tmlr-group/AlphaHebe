"""Version gate for the sole supported Apollo execution port."""

from typing import Any


def require_runtime():
    import alphaapollo.native_runtime as runtime

    version = getattr(runtime, "NATIVE_RUNTIME_API_VERSION", None)
    if type(version) is not int or version != 1:
        raise RuntimeError("Native training requires Apollo native runtime API version 1")
    return runtime


def __getattr__(name: str) -> Any:
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(require_runtime(), name)

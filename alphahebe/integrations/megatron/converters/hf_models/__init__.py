"""Historical package exports from :mod:`alphahebe.backends.megatron.converters.hf_models`.

Keep this package path distinct so legacy child imports cannot load a second
copy of a canonical registry or implementation.
"""

from importlib import import_module as _import_module

_implementation = _import_module("alphahebe.backends.megatron.converters.hf_models")
__all__ = list(getattr(_implementation, "__all__", ()))


def __getattr__(name):
    return getattr(_implementation, name)

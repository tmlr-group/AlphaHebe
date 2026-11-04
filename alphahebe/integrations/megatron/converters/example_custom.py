"""Compatibility module for :mod:`alphahebe.backends.megatron.converters.example_custom`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.megatron.converters.example_custom")

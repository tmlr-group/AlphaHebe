"""Compatibility module for :mod:`alphahebe.backends.megatron.archs.causal_mlp_model`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.megatron.archs.causal_mlp_model")

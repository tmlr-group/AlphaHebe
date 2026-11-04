"""Compatibility module for :mod:`alphahebe.backends.megatron.forward.masked_diffusion`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.megatron.forward.masked_diffusion")

"""Compatibility module for :mod:`alphahebe.backends.megatron.datasets.gpt_mmap`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.megatron.datasets.gpt_mmap")

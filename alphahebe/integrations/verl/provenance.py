"""Compatibility module for :mod:`alphahebe.backends.verl.provenance`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.verl.provenance")

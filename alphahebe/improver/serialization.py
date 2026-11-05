"""Compatibility alias for :mod:`alphahebe.control.improvement.serialization`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.control.improvement.serialization")

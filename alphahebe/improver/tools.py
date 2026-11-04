"""Compatibility alias for :mod:`alphahebe.control.improvement.tools`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.control.improvement.tools")

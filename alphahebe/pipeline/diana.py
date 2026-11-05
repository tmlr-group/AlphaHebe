"""Compatibility alias for :mod:`alphahebe.workflows.fixed.diana`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.workflows.fixed.diana")

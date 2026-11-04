"""Compatibility alias for :mod:`alphahebe.workflows.fixed.runtime`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.workflows.fixed.runtime")

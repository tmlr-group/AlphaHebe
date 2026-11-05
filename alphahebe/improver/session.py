"""Compatibility alias for :mod:`alphahebe.workflows.improvement`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.workflows.improvement")

"""Compatibility alias for :mod:`alphahebe.workflows.fixed.pi_native_program`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.workflows.fixed.pi_native_program")

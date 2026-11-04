"""Compatibility alias for the canonical text optimization owner."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module(
    "alphahebe.text_opt_methods.gepa.reflection.controller"
)

"""Compatibility alias for the canonical optimization composition entry."""

import importlib
import sys

sys.modules[__name__] = importlib.import_module("alphahebe.workflows.optimize_anything")

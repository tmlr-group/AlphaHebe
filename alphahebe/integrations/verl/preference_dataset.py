"""Compatibility module for :mod:`alphahebe.backends.verl.preference_dataset`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.verl.preference_dataset")

"""Historical module export for alphahebe.backends.verl.rollout_tensors."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.verl.rollout_tensors")

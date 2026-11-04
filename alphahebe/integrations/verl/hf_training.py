"""Historical module export for alphahebe.backends.verl.hf_training."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.verl.hf_training")

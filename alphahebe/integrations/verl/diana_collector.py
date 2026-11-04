"""Historical module export for alphahebe.integrations.diana.training.collector."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.integrations.diana.training.collector")

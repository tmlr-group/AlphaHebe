"""Historical import for the canonical CausalMLP HuggingFace implementation."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module(
    "alphahebe.backends.megatron.converters.hf_models.modeling_causal_mlp"
)

"""Compatibility module for :mod:`alphahebe.backends.megatron.tokenizers.null_tokenizer`."""

import sys
from importlib import import_module

sys.modules[__name__] = import_module("alphahebe.backends.megatron.tokenizers.null_tokenizer")

"""Abstract base classes + the generic registry for the modular pretrain package.

These are the stable contracts every pluggable pretrain component implements. Concrete
components live one-file-each under ``../tokenizers``, ``../datasets``, ``../archs``,
``../forward``, ``../converters`` and register into a per-kind ``Registry``.
"""

from __future__ import annotations

from alphahebe.backends.megatron.base.converter import BaseCheckpointConverter
from alphahebe.backends.megatron.base.dataset import BaseDatasetProvider
from alphahebe.backends.megatron.base.forward import BaseForwardStep
from alphahebe.backends.megatron.base.model import BaseModelBuilder
from alphahebe.backends.megatron.base.registry import Registry
from alphahebe.backends.megatron.base.tokenizer import BaseTokenizer

__all__ = [
    "Registry",
    "BaseTokenizer",
    "BaseDatasetProvider",
    "BaseModelBuilder",
    "BaseForwardStep",
    "BaseCheckpointConverter",
]

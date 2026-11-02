"""Optional Megatron-LM pretraining and HuggingFace checkpoint conversion.

The native training entry is ``alphahebe.integrations.megatron.main_pretrain``.
This is a verl-free leaf: corpus/model/forward components run through Megatron's
own argument parser, and the exported HuggingFace directory is the interface to
other trainers. Converters resolve through ``converters.get_converter``.

Importing this package loads no training dependencies. See the adjacent README
for component ownership, native runtime requirements and portable entry points.
"""

__all__: list[str] = []

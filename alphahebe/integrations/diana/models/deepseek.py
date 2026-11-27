"""Checkpoint-bound DeepSeek adapter; Diana owns native execution and capture."""

from alphadiana.harness.registry import register_agent

from alphahebe.integrations.diana._internal.native_training import NativeCheckpointHarness


@register_agent("hebe_deepseek")
class DeepSeekCheckpointHarness(NativeCheckpointHarness):
    name = "hebe_deepseek"
    native_name = "deepseek_harness"

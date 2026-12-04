"""Checkpoint-bound Pi adapter; Diana owns native execution and capture."""

from alphadiana.harness.registry import register_agent

from alphahebe.integrations.diana._internal.native_training import NativeCheckpointHarness


@register_agent("hebe_pi")
class PiCheckpointHarness(NativeCheckpointHarness):
    name = "hebe_pi"
    native_name = "pi"

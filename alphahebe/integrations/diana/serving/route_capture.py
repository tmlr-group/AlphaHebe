"""Scoped vLLM 0.19.1 hybrid-cache route-buffer fix for actual generation.

KV block IDs span num_blocks in each group, not num_blocks / group_count.
Both producer and scheduler reader must use the attention group's block size.
The worker still captures the router choices made by the original forward.
"""

from importlib.metadata import version
from types import MethodType
from unittest.mock import patch

from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    RoutedExpertsReader,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec

from alphahebe.integrations.diana.serving.fp32_gdn import FP32GDNWorker


def route_capacity(config, parallel):
    if version("vllm") != "0.19.1":
        raise RuntimeError("hybrid route buffer backport is only for vLLM 0.19.1")
    if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        raise ValueError("route capture does not support context parallelism")
    for index, group in enumerate(config.kv_cache_groups):
        if isinstance(group.kv_cache_spec, AttentionSpec):
            return index, config.num_blocks * group.kv_cache_spec.block_size
    raise ValueError("route capture requires an attention KV group")


def _initialize_capture(runner):
    runner.routed_experts_attn_gid, runner.max_num_kv_tokens = route_capacity(
        runner.kv_cache_config, runner.vllm_config.parallel_config
    )
    capturer = RoutedExpertsCapturer.create()
    capturer.init_buffer(
        max_num_batched_tokens=runner.scheduler_config.max_num_batched_tokens,
        max_num_kv_tokens=runner.max_num_kv_tokens,
        vllm_config=runner.vllm_config,
    )

    # Missing captures must remain invalid instead of looking like expert zero.
    def clear(instance):
        instance._device_buffer.fill_(-1)

    capturer.clear_buffer = MethodType(clear, capturer)
    runner._bind_routed_experts_capturer(capturer)
    runner.routed_experts_initialized = True


class RouteCaptureWorker(FP32GDNWorker):
    def initialize_from_config(self, kv_cache_config):
        self.model_runner.init_routed_experts_capturer = MethodType(
            _initialize_capture, self.model_runner
        )
        super().initialize_from_config(kv_cache_config)


class RouteCaptureScheduler(Scheduler):
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        group, capacity = route_capacity(kv_cache_config, vllm_config.parallel_config)
        original = RoutedExpertsReader.attach_buffer

        def attach(reader, max_num_kv_tokens, vllm_config):
            return original(reader, max_num_kv_tokens=capacity, vllm_config=vllm_config)

        # Scheduler construction is synchronous and confined to this engine
        # process. Restore the original method before serving any requests.
        with patch.object(RoutedExpertsReader, "attach_buffer", attach):
            super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self.routed_experts_attn_gid = group
        self.max_num_kv_tokens = capacity

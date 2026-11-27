"""Pure native-serving configuration; no harness, HTTP client or model imports."""

import os
import re
from collections.abc import Mapping
from pathlib import Path

_VLLM_API_MODULES = {
    "0.12.0": (
        "vllm.entrypoints.openai.protocol",
        "vllm.entrypoints.openai.tool_parsers",
    ),
    "0.19.0": (
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.tool_parsers",
    ),
    "0.19.1": (
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.tool_parsers",
    ),
    "0.21.0": (
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.tool_parsers",
    ),
    "0.24.0": (
        "vllm.entrypoints.openai.chat_completion.protocol",
        "vllm.tool_parsers",
    ),
}


def vllm_api_modules(vllm_version, tool_call_parser):
    """Resolve only explicitly supported capture APIs; never guess from a version."""
    if not isinstance(vllm_version, str) or vllm_version not in _VLLM_API_MODULES:
        raise ValueError(
            "vllm_version must select a supported API profile: " + ", ".join(_VLLM_API_MODULES)
        )
    if not isinstance(tool_call_parser, str) or not re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_-]*", tool_call_parser
    ):
        raise ValueError("tool_call_parser must name a registered vLLM parser")
    return _VLLM_API_MODULES[vllm_version]


def validate_settings(settings):
    python = Path(settings["inference_python"])
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("inference_python must be an absolute installed executable")
    for key in ("max_model_len", "max_model_calls", "timeout", "startup_timeout"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if type(settings.get("finalize_at_budget", False)) is not bool:
        raise ValueError("finalize_at_budget must be a boolean")
    if "context_window" in settings:
        context_window = settings["context_window"]
        if type(context_window) is not int or context_window <= 0:
            raise ValueError("context_window must be a positive integer")
        if context_window > settings["max_model_len"]:
            raise ValueError("context_window must not exceed max_model_len")
    logprob_format = settings.get("logprob_format", "native")
    if not isinstance(logprob_format, str) or logprob_format not in {"native", "token-id-content"}:
        raise ValueError("unsupported native capture logprob_format")
    fraction = settings["gpu_memory_utilization"]
    if type(fraction) not in (float, int) or not 0 < fraction < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    parallel_size = settings.get("tensor_parallel_size", 1)
    if type(parallel_size) is not int or parallel_size < 1:
        raise ValueError("tensor_parallel_size must be a positive integer")
    dtype = settings.get("inference_dtype", "bfloat16")
    if not isinstance(dtype, str) or dtype not in {"bfloat16", "float32"}:
        raise ValueError("inference_dtype must be bfloat16 or float32")
    if settings.get("inference_dtype") == "float32" and settings.get("gdn_prefill_backend") in {
        "triton",
        "flashinfer",
    }:
        raise ValueError("Gated DeltaNet native serving requires bfloat16")
    vllm_api_modules(
        settings.get("vllm_version", "0.12.0"), settings.get("tool_call_parser", "hermes")
    )
    if "gdn_prefill_backend" in settings and (
        settings.get("vllm_version") not in {"0.19.0", "0.19.1", "0.24.0"}
        or settings["gdn_prefill_backend"] not in {"triton", "flashinfer", "torch"}
    ):
        raise ValueError("gdn_prefill_backend requires a supported vLLM GDN profile")
    if settings.get("gdn_prefill_backend") == "torch" and (
        settings.get("inference_dtype") != "float32"
        or settings.get("vllm_version") not in {"0.19.1", "0.24.0"}
    ):
        raise ValueError("Torch GDN requires explicit FP32 and vLLM 0.19.1/0.24.0")
    if "inference_offload" in settings:
        offload = settings["inference_offload"]
        if settings.get("vllm_version") != "0.24.0":
            raise ValueError("inference_offload requires vLLM 0.24.0")
        if not isinstance(offload, Mapping) or set(offload) != {
            "group_size",
            "num_in_group",
            "prefetch_step",
        }:
            raise ValueError("inference_offload requires explicit prefetch group settings")
        if any(type(value) is not int or value < 1 for value in offload.values()):
            raise ValueError("inference_offload values must be positive integers")
        if offload["num_in_group"] > offload["group_size"]:
            raise ValueError("offloaded layers must not exceed the prefetch group size")
    if "prefill_token_budget" in settings:
        budget = settings["prefill_token_budget"]
        if type(budget) is not int or not 0 < budget <= settings["max_model_len"]:
            raise ValueError("prefill_token_budget must be positive and within max_model_len")
    if "inference_library_path" in settings and (
        not isinstance(settings["inference_library_path"], str)
        or not settings["inference_library_path"]
        or "\x00" in settings["inference_library_path"]
    ):
        raise ValueError("inference_library_path must be a nonempty library-path string")


def checkpoint_settings(config):
    defaults = {
        "max_model_len": 16384,
        "max_model_calls": 16,
        "finalize_at_budget": False,
        "timeout": 300,
        "startup_timeout": 240,
        "gpu_memory_utilization": 0.35,
    }
    runtime = config.get("runtime", "podman")
    required = (
        {"inference_python", "image"}
        if runtime == "podman"
        else {"inference_python", "process_root"}
    )
    executables = {"pi_bin", "dsh_python"} & set(config)
    if runtime == "process" and len(executables) != 1:
        raise ValueError("process native settings require exactly one of pi_bin or dsh_python")
    if runtime not in {"podman", "process"}:
        raise ValueError("unsupported native runtime")
    optional = {
        "runtime",
        "pi_bin",
        "dsh_python",
        "process_root",
        "inference_library_path",
        "system_prompt",
        "context_window",
        "tensor_parallel_size",
        "tool_call_parser",
        "vllm_version",
        "gdn_prefill_backend",
        "inference_dtype",
        "logprob_format",
        "inference_offload",
        "prefill_token_budget",
    }
    if not required <= set(config) or set(config) - (required | set(defaults) | optional):
        raise ValueError("unsupported or missing checkpoint-bound native settings")
    settings = {**defaults, **config}
    validate_settings(settings)
    if settings["max_model_calls"] > 1024:
        raise ValueError("Native max_model_calls must be no greater than 1024")
    if runtime == "process":
        from alphahebe.integrations.diana.runtime.native import native_harness

        native_harness().validate_process_settings(settings, next(iter(executables)))
        return settings
    if not isinstance(settings["image"], str) or not re.fullmatch(
        r"(?:sha256:|[^\s]+@sha256:)[0-9a-f]{64}", settings["image"]
    ):
        raise ValueError("Native image must be an immutable locally installed Podman image")
    if "system_prompt" in settings and not isinstance(settings["system_prompt"], str):
        raise ValueError("Native system_prompt must be text")
    return settings


def vllm_resource_options(settings):
    """Translate admitted resource controls for both training and owned serving."""
    options = {}
    if "inference_offload" in settings:
        offload = settings["inference_offload"]
        options.update(
            offload_backend="prefetch",
            offload_group_size=offload["group_size"],
            offload_num_in_group=offload["num_in_group"],
            offload_prefetch_step=offload["prefetch_step"],
        )
    if "prefill_token_budget" in settings:
        options.update(
            max_num_batched_tokens=settings["prefill_token_budget"],
            enable_chunked_prefill=True,
        )
    return options

"""Owned offline vLLM serving for checkpoint-bound sampling and evaluation."""

from __future__ import annotations

import os
import re
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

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
}


def vllm_api_modules(vllm_version, tool_call_parser):
    """Resolve only explicitly supported capture APIs; never guess from a version."""
    if not isinstance(vllm_version, str) or vllm_version not in _VLLM_API_MODULES:
        raise ValueError(
            "vllm_version must select a supported API profile: 0.12.0, 0.19.0, or 0.19.1"
        )
    if not isinstance(tool_call_parser, str) or not re.fullmatch(
        r"[A-Za-z][A-Za-z0-9_-]*", tool_call_parser
    ):
        raise ValueError("tool_call_parser must name a registered vLLM parser")
    return _VLLM_API_MODULES[vllm_version]


class CheckpointServer:
    """Never attach to an arbitrary endpoint and assume its display name attests weights."""

    def __init__(self, checkpoint, settings):
        validate_settings(settings)
        self.checkpoint = checkpoint
        self.settings = dict(settings)
        self.process = None
        self.log = None
        self.key = secrets.token_hex(32)
        self.model_name = "hebe-" + checkpoint.policy.weights_digest

    def start(self):
        self.checkpoint.verify()
        python = self.settings["inference_python"]
        env = {
            key: value
            for key, value in os.environ.items()
            if key in {"PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "CUDA_VISIBLE_DEVICES"}
        }
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_API_KEY=self.key)
        if self.settings.get("inference_library_path"):
            env["LD_LIBRARY_PATH"] = self.settings["inference_library_path"]
        version = subprocess.check_output(
            [python, "-c", "from importlib.metadata import version; print(version('vllm'))"],
            env=env,
            text=True,
            timeout=30,
        ).strip()
        requested_version = self.settings.get("vllm_version", "0.12.0")
        if version != requested_version:
            raise ValueError(
                f"checkpoint token capture requested vLLM {requested_version}, found {version}"
            )
        parallel_size = self.settings.get("tensor_parallel_size", 1)
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and parallel_size > len([gpu for gpu in visible.split(",") if gpu]):
            raise ValueError("tensor_parallel_size exceeds the explicitly visible GPU count")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        command = [
            python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            self.checkpoint.directory,
            "--served-model-name",
            self.model_name,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            str(parallel_size),
            "--max-model-len",
            str(self.settings["max_model_len"]),
            "--gpu-memory-utilization",
            str(self.settings["gpu_memory_utilization"]),
            "--max-num-seqs",
            "1",
            "--enforce-eager",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            self.settings.get("tool_call_parser", "hermes"),
            "--generation-config",
            "vllm",
        ]
        # 0.19 removed the old disabling flag and defaults enable_log_requests
        # to False. Do not pass an obsolete flag or enable private prompt logs.
        if requested_version == "0.12.0":
            command.append("--disable-log-requests")
        if "gdn_prefill_backend" in self.settings:
            command.extend(["--gdn-prefill-backend", self.settings["gdn_prefill_backend"]])
        self.log = tempfile.TemporaryFile(mode="w+b")
        # Inherit Diana worker's process group: its cancellation owns all descendants.
        try:
            self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=self.log)
            deadline = time.monotonic() + self.settings["startup_timeout"]
            with httpx.Client(trust_env=False, timeout=2) as client:
                while True:
                    if self.process.poll() is not None:
                        raise RuntimeError("owned inference server exited during startup")
                    try:
                        response = client.get(
                            self.url + "/v1/models", headers={"Authorization": "Bearer " + self.key}
                        )
                        response.raise_for_status()
                        if [item["id"] for item in response.json()["data"]] != [self.model_name]:
                            raise RuntimeError("unexpected model at owned inference endpoint")
                        break
                    except httpx.HTTPError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("owned inference startup timed out") from None
                        time.sleep(0.5)
            self.checkpoint.verify()
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        if self.log is not None:
            self.log.seek(0, 2)
            size = self.log.tell()
            self.log.seek(max(0, size - 12000))
            # Keep a bounded diagnostic in the private worker log, never publish credentials.
            print(self.log.read().decode(errors="replace").replace(self.key, "[local-key]"))
            self.log.close()
            self.log = None


def validate_settings(settings):
    python = Path(settings["inference_python"])
    if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("inference_python must be an absolute installed executable")
    for key in ("max_model_len", "max_model_calls", "timeout", "startup_timeout"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    fraction = settings["gpu_memory_utilization"]
    if type(fraction) not in (float, int) or not 0 < fraction < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    parallel_size = settings.get("tensor_parallel_size", 1)
    if type(parallel_size) is not int or parallel_size < 1:
        raise ValueError("tensor_parallel_size must be a positive integer")
    vllm_api_modules(
        settings.get("vllm_version", "0.12.0"), settings.get("tool_call_parser", "hermes")
    )
    if "gdn_prefill_backend" in settings and (
        settings.get("vllm_version") not in {"0.19.0", "0.19.1"}
        or settings["gdn_prefill_backend"] not in {"triton", "flashinfer"}
    ):
        raise ValueError(
            "gdn_prefill_backend requires vLLM 0.19.0/0.19.1 and triton or flashinfer"
        )
    if "inference_library_path" in settings and (
        not isinstance(settings["inference_library_path"], str)
        or not settings["inference_library_path"]
        or "\x00" in settings["inference_library_path"]
    ):
        raise ValueError("inference_library_path must be a nonempty library-path string")

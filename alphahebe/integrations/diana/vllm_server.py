"""An owned, offline vLLM process bound to one verified checkpoint (SFT only)."""

from __future__ import annotations

import os
import secrets
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx


class CheckpointServer:
    """Never attach to an arbitrary endpoint and assume its display name attests weights."""

    def __init__(self, checkpoint, settings):
        self.checkpoint = checkpoint
        self.settings = settings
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
        if version != "0.12.0":
            raise ValueError("checkpoint token capture requires the tested vLLM 0.12.0 API")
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
            "--max-model-len",
            str(self.settings["max_model_len"]),
            "--gpu-memory-utilization",
            str(self.settings["gpu_memory_utilization"]),
            "--max-num-seqs",
            "1",
            "--enforce-eager",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
            "--generation-config",
            "vllm",
            "--disable-log-requests",
        ]
        self.log = tempfile.TemporaryFile(mode="w+b")
        # Inherit Diana worker's process group: its cancellation owns all descendants.
        self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=self.log)
        try:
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

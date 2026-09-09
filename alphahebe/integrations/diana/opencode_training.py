"""SFT-only checkpoint adapter around Diana's real, Docker-isolated OpenCode loop."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from dataclasses import asdict

from alphadiana.harness.base import Agent
from alphadiana.harness.opencode.agent import OpenCodeAgent
from alphadiana.harness.registry import register_agent

from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.integrations.diana.token_capture import NativeCapture, TokenCaptureEndpoint
from alphahebe.integrations.diana.vllm_server import CheckpointServer, validate_settings
from alphahebe.integrations.huggingface import validate_checkpoint
from alphahebe.search.model.sampling import SamplingPlan


@register_agent("hebe_opencode_sft")
class OpenCodeSFTHarness(Agent):
    name = "hebe_opencode_sft"
    version = "1"
    hebe_checkpoint_contract = "v1"

    def setup(self, config):
        defaults = {
            "max_model_len": 16384,
            "max_model_calls": 16,
            "timeout": 300,
            "startup_timeout": 240,
            "gpu_memory_utilization": 0.35,
        }
        required = {
            "checkpoint",
            "hebe_sampling",
            "hebe_checkpoint_contract",
            "device",
            "inference_python",
            "controller_image",
        }
        allowed = required | set(defaults) | {"inference_library_path", "system_prompt"}
        if not required <= set(config) or set(config) - allowed:
            raise ValueError("unsupported or missing OpenCode SFT harness settings")
        self.settings = {**defaults, **config}
        validate_settings(self.settings)
        if config["device"] != "cuda" or not re.fullmatch(
            r"[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ):
            raise ValueError("OpenCode checkpoint sampling requires one explicitly confined GPU")
        if config["hebe_checkpoint_contract"] != "v1":
            raise ValueError("unsupported checkpoint capture contract")
        image = config["controller_image"]
        if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise ValueError(
                "controller_image must be an immutable, locally installed Docker image ID"
            )
        resolved = subprocess.check_output(
            ["docker", "image", "inspect", image, "--format", "{{.Id}}"], text=True, timeout=20
        ).strip()
        if resolved != image:
            raise ValueError("controller image identity mismatch")
        if "system_prompt" in config and not isinstance(config["system_prompt"], str):
            raise ValueError("system_prompt must be text")
        self.checkpoint = ModelCheckpoint.from_dict(config["checkpoint"])
        validate_checkpoint(self.checkpoint)
        values = dict(config["hebe_sampling"])
        values["policy"] = PolicyIdentity(**values["policy"])
        self.plan = SamplingPlan(**values)
        if self.plan.policy != self.checkpoint.policy:
            raise ValueError("sampling plan differs from bound checkpoint")
        if self.plan.max_new_tokens >= self.settings["max_model_len"]:
            raise ValueError("response budget leaves no room for a prompt")
        self.lock = threading.Lock()
        self.backend = CheckpointServer(self.checkpoint, self.settings)
        self.backend.start()

    def solve(self, task, sandbox=None):
        if task.ground_truth is not None:
            raise PermissionError("OpenCode SFT requires Diana's public task boundary")
        if sandbox is not None or task.attachments:
            raise ValueError(
                "first OpenCode SFT adapter accepts text tasks in its fresh Docker workspace"
            )
        index = task.metadata.get("sample_index")
        if (
            type(index) is not int
            or not 0 <= index < self.plan.group_size
            or task.task_id not in self.plan.task_ids
        ):
            raise ValueError("task/sample is outside the authorized plan")
        with self.lock:
            self.checkpoint.verify()
            capture = NativeCapture(
                self.plan,
                task.task_id,
                index,
                self.backend.model_name,
                self.settings["max_model_calls"],
            )
            with TokenCaptureEndpoint(self.backend, capture, self.settings["timeout"]) as endpoint:
                agent = OpenCodeAgent()
                settings = {
                    "model": "custom/" + self.backend.model_name,
                    "model_name": self.backend.model_name,
                    "api_base": endpoint.url + "/v1",
                    "api_key": endpoint.key,
                    "controller_mode": "docker",
                    "controller_network": "host",
                    "controller_image": self.settings["controller_image"],
                    "timeout": self.settings["timeout"],
                    "tool_call": True,
                    "persistent_memory": False,
                    "oracle_feedback": False,
                    "context_limit": self.settings["max_model_len"],
                    "output_limit": self.plan.max_new_tokens,
                }
                if "system_prompt" in self.settings:
                    settings["system_prompt"] = self.settings["system_prompt"]
                try:
                    agent.setup(settings)
                    response = agent.solve(task)
                finally:
                    agent.teardown()
            if response.metadata.get("returncode") != 0 or response.finish_reason in {
                "timeout",
                "agent_empty_output",
            }:
                raise ValueError("OpenCode did not finish; partial trajectories are not trainable")
            turns = capture.finish()
            self.checkpoint.verify()
            response.metadata["hebe_training"] = {
                "tokens_native": True,
                "trajectory_complete": True,
                "round_id": self.plan.round_id,
                "policy": asdict(self.checkpoint.policy),
                "sampling_plan": asdict(self.plan),
                "turns": [asdict(turn) for turn in turns],
                "supported_algorithms": ["sft"],
            }
            response.workspace_file_contents["native_training_calls.json"] = json.dumps(
                capture.calls
            )
            response.workspace_file_contents["opencode_config.json"] = (
                response.workspace_file_contents.get("opencode_config.json", "").replace(
                    endpoint.key, "[ephemeral-local-key]"
                )
            )
            return response

    def teardown(self):
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend.close()

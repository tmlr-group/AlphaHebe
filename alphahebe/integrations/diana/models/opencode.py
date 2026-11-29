"""Checkpoint evaluation/SFT and shared execution of Diana's real OpenCode loop."""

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
from alphahebe.integrations.bindings.huggingface import resolve_checkpoint
from alphahebe.integrations.diana._internal.native_config import validate_settings
from alphahebe.integrations.diana.serving.token_capture import NativeCapture, TokenCaptureEndpoint
from alphahebe.integrations.diana.serving.vllm_server import CheckpointServer
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@register_agent("hebe_opencode")
class OpenCodeHarness(Agent):
    name = "hebe_opencode"
    version = "1"
    hebe_checkpoint_contract = "v1"

    def setup(self, config):
        bound = {"checkpoint", "hebe_sampling", "hebe_checkpoint_contract", "device"}
        if not bound <= set(config):
            raise ValueError("unsupported or missing OpenCode SFT harness settings")
        self.settings = checkpoint_settings({k: v for k, v in config.items() if k not in bound})
        if config["device"] != "cuda" or not re.fullmatch(
            r"[0-9]+", os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ):
            raise ValueError("OpenCode checkpoint sampling requires one explicitly confined GPU")
        if config["hebe_checkpoint_contract"] != "v1":
            raise ValueError("unsupported checkpoint capture contract")
        self.checkpoint = ModelCheckpoint.from_dict(config["checkpoint"])
        resolve_checkpoint(self.checkpoint)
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
        validate_task(task, getattr(self, "plan", None), sandbox)
        with self.lock:
            self.checkpoint.resolve_directory()
            response = run_episode(task, self.plan, self.settings, self.backend)
            self.checkpoint.resolve_directory()
            return response

    def teardown(self):
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend.close()


def validate_task(task, plan, sandbox=None):
    if task.ground_truth is not None:
        raise PermissionError("OpenCode requires Diana's public task boundary")
    if sandbox is not None or task.attachments:
        raise ValueError("first OpenCode adapter accepts text tasks in its fresh Docker workspace")
    index = task.metadata.get("sample_index")
    if (
        type(index) is not int
        or not 0 <= index < plan.group_size
        or task.task_id not in plan.task_ids
    ):
        raise ValueError("task/sample is outside the authorized plan")


def checkpoint_settings(config):
    """One configuration for OpenCode execution and separate checkpoint evaluation."""
    defaults = {
        "max_model_len": 16384,
        "max_model_calls": 16,
        "timeout": 300,
        "startup_timeout": 240,
        "gpu_memory_utilization": 0.35,
    }
    required = {"inference_python", "controller_image"}
    if not required <= set(config) or set(config) - (
        required | set(defaults) | {"inference_library_path", "system_prompt"}
    ):
        raise ValueError("unsupported or missing OpenCode harness settings")
    settings = {**defaults, **config}
    validate_settings(settings)
    if "system_prompt" in config and not isinstance(config["system_prompt"], str):
        raise ValueError("system_prompt must be text")
    image = config["controller_image"]
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise ValueError("controller_image must be an immutable, locally installed Docker image ID")
    resolved = subprocess.check_output(
        ["docker", "image", "inspect", image, "--format", "{{.Id}}"],
        text=True,
        timeout=20,
    ).strip()
    if resolved != image:
        raise ValueError("controller image identity mismatch")
    return settings


def run_episode(task, plan, settings, backend, *, complete=None, publication=None):
    """Reuse the native harness, with an owned snapshot or injected live token service."""
    validate_task(task, plan)
    index = task.metadata["sample_index"]
    # Serial ownership is held by the caller for the complete episode.
    capture = NativeCapture(
        plan,
        task.task_id,
        index,
        backend.model_name,
        settings["max_model_calls"],
        require_logprobs=publication is not None,
    )
    with TokenCaptureEndpoint(backend, capture, settings["timeout"], complete=complete) as endpoint:
        agent = OpenCodeAgent()
        agent_settings = {
            "model": "custom/" + backend.model_name,
            "model_name": backend.model_name,
            "api_base": endpoint.url + "/v1",
            "api_key": endpoint.key,
            "controller_mode": "docker",
            "controller_network": "host",
            "controller_image": settings["controller_image"],
            "timeout": settings["timeout"],
            "tool_call": True,
            "persistent_memory": False,
            "oracle_feedback": False,
            "context_limit": settings["max_model_len"],
            "output_limit": plan.max_new_tokens,
        }
        if "system_prompt" in settings:
            agent_settings["system_prompt"] = settings["system_prompt"]
        try:
            agent.setup(agent_settings)
            response = agent.solve(task)
        finally:
            agent.teardown()
    if response.metadata.get("returncode") != 0 or response.finish_reason in {
        "timeout",
        "agent_empty_output",
    }:
        raise ValueError("OpenCode did not finish; partial trajectories are not trainable")
    turns = capture.finish()
    response.metadata["hebe_training"] = {
        "tokens_native": True,
        "trajectory_complete": True,
        "round_id": plan.round_id,
        "policy": asdict(plan.policy),
        "sampling_plan": asdict(plan),
        "turns": [asdict(turn) for turn in turns],
        "supported_algorithms": ["grpo"] if publication else ["sft"],
    }
    if publication is not None:
        response.metadata["hebe_training"]["policy_publication"] = publication
    response.workspace_file_contents["native_training_calls.json"] = json.dumps(capture.calls)
    response.workspace_file_contents["opencode_config.json"] = response.workspace_file_contents.get(
        "opencode_config.json", ""
    ).replace(endpoint.key, "[ephemeral-local-key]")
    return response

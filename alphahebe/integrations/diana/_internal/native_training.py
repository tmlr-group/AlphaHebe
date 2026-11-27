"""Checkpoint and live-policy binding for Diana native Podman harnesses.

No agent loop, token capture or container implementation lives in Hebe. Diana's
native agent owns all three; this adapter supplies an owned policy endpoint and an
immutable sampling plan, then checks the cross-repository result identity.
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import asdict
from pathlib import Path

from alphadiana.harness.base import Agent

from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.integrations.diana._internal.native_config import checkpoint_settings
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.serving.policy_server import PolicyServer
from alphahebe.integrations.diana.serving.vllm_server import CheckpointServer
from alphahebe.integrations.diana.training.capture import native_capture_type
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan

_EXECUTION_ID = re.compile(r"[0-9a-f]{32}")
_BOUND = {"checkpoint", "hebe_sampling", "hebe_checkpoint_contract", "device", "_execution_id"}


def validate_task(task, plan, sandbox=None):
    if task.ground_truth is not None:
        raise PermissionError("Native training requires Diana's public task boundary")
    if sandbox is not None:
        raise ValueError(
            "Native harness owns its task isolation; an additional sandbox is unsupported"
        )
    index = task.metadata.get("sample_index")
    if (
        type(index) is not int
        or not 0 <= index < plan.group_size
        or task.task_id not in plan.task_ids
    ):
        raise ValueError("Native task/sample is outside the authorized sampling plan")


def record_execution(directory, execution_id, *, settings=None):
    """Persist the cleanup authority before dispatch, including failed rounds."""
    if not isinstance(execution_id, str) or not _EXECUTION_ID.fullmatch(execution_id):
        raise ValueError("Native execution identity must contain exactly 32 lowercase hex digits")
    with (Path(directory) / "native-execution.json").open("x") as target:
        record = {"execution_id": execution_id}
        if settings and settings.get("runtime") == "process":
            record.update(runtime="process", process_root=settings["process_root"])
        json.dump(record, target)


def cleanup_execution(directory):
    """Reclaim only the exact execution label recorded by this job owner."""
    path = Path(directory) / "native-execution.json"
    if not path.exists():
        return
    record = json.loads(path.read_text())
    execution_id = record.get("execution_id") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or set(record) not in ({"execution_id"}, {"execution_id", "runtime", "process_root"})
        or not isinstance(execution_id, str)
        or not _EXECUTION_ID.fullmatch(execution_id)
    ):
        raise ValueError("invalid native execution cleanup lease")
    if record.get("runtime") == "process":
        from alphahebe.integrations.diana.runtime.native import native_harness

        native_harness().cleanup_process_execution(execution_id, record["process_root"])
    else:
        from alphahebe.integrations.diana.runtime.native import native_harness

        native_harness().cleanup_podman_execution(execution_id)


def new_native_agent(name):
    from alphadiana.harness.deepseek_harness.agent import DeepSeekHarnessAgent
    from alphadiana.harness.pi.agent import PiAgent

    agents = {"pi": PiAgent, "deepseek_harness": DeepSeekHarnessAgent}
    if name not in agents:
        raise ValueError("Unsupported native training harness")
    return agents[name]()


def run_episode(
    task, plan, settings, backend, *, native_name, execution_id, complete=None, publication=None
):
    validate_task(task, plan)
    if not isinstance(execution_id, str) or not _EXECUTION_ID.fullmatch(execution_id):
        raise ValueError("Native execution identity must contain exactly 32 lowercase hex digits")
    capture_type = native_capture_type()
    agent = new_native_agent(native_name)
    algorithm = "grpo" if publication is not None else "sft"
    publication = publication or "checkpoint-" + plan.policy.weights_digest
    with PolicyServer(backend, plan, publication, settings["timeout"], complete=complete) as server:
        config = {
            **(
                {"image": settings["image"]}
                if settings.get("runtime", "podman") == "podman"
                else {
                    key: settings[key]
                    for key in ("runtime", "pi_bin", "dsh_python", "process_root")
                    if key in settings
                }
            ),
            "model": backend.model_name,
            "api_base": server.url + "/v1",
            "api_key": server.key,
            "timeout": settings["timeout"],
            "max_tokens": plan.max_new_tokens,
            "_execution_id": execution_id,
            "training": {
                **asdict(plan),
                "enabled": True,
                "algorithm": algorithm,
                "model_identity": dict(server.model_identity),
                "policy_publication": publication,
                "max_calls": settings["max_model_calls"],
                "finalize_at_budget": settings.get("finalize_at_budget", False),
                "require_logprobs": algorithm == "grpo",
                "require_policy_attestation": True,
                "require_model_attestation": True,
                "logprob_format": settings.get("logprob_format", "native"),
                "chat_template_kwargs": {"enable_thinking": False},
            },
        }
        if native_name == "pi":
            config["context_window"] = settings.get("context_window", settings["max_model_len"])
        elif "context_window" in settings:
            config["context_window"] = settings["context_window"]
        if "system_prompt" in settings:
            config["system_prompt"] = settings["system_prompt"]
        try:
            agent.setup(config)
            response = agent.solve(task)
        finally:
            agent.teardown()
        capture = response.metadata.get("hebe_training", {})
        expected = {
            "schema": "alphadiana.native-training.v1",
            "harness": native_name,
            "tokens_native": True,
            "trajectory_complete": True,
            "round_id": plan.round_id,
            "task_id": task.task_id,
            "sample_index": task.metadata["sample_index"],
            "policy": asdict(plan.policy),
            "sampling_plan": asdict(plan),
            "model_identity": server.model_identity,
            "policy_publication": publication,
            "policy_attestation": "verified",
        }
        if not isinstance(capture, dict) or any(
            canonical_bytes(capture.get(key)) != canonical_bytes(value)
            for key, value in expected.items()
        ):
            raise ValueError("Native capture differs from the bound policy or sampling plan")
        capture_type.from_dict(capture)
        return response


class NativeCheckpointHarness(Agent):
    native_name = ""
    version = "1"
    hebe_checkpoint_contract = "v1"

    def setup(self, config):
        if not _BOUND <= set(config):
            raise ValueError("unsupported or missing checkpoint-bound native settings")
        self.settings = checkpoint_settings(
            {key: value for key, value in config.items() if key not in _BOUND}
        )
        if config["hebe_checkpoint_contract"] != "v1":
            raise ValueError("unsupported Native checkpoint capture contract")
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if (
            config["device"] != "cuda"
            or not re.fullmatch(r"[0-9]+(,[0-9]+)*", visible)
            or len(set(visible.split(","))) != len(visible.split(","))
        ):
            raise ValueError("Native checkpoint sampling requires explicitly confined CUDA devices")
        self.execution_id = config["_execution_id"]
        if not isinstance(self.execution_id, str) or not _EXECUTION_ID.fullmatch(self.execution_id):
            raise ValueError(
                "Native execution identity must contain exactly 32 lowercase hex digits"
            )
        self.checkpoint = ModelCheckpoint.from_dict(config["checkpoint"])
        values = dict(config["hebe_sampling"])
        values["policy"] = PolicyIdentity(**values["policy"])
        self.plan = SamplingPlan(**values)
        if self.plan.policy != self.checkpoint.policy:
            raise ValueError("Native sampling plan differs from the bound checkpoint")
        context_window = self.settings.get("context_window", self.settings["max_model_len"])
        if self.plan.max_new_tokens >= context_window:
            raise ValueError("Native response budget leaves no room for a prompt")
        self.lock = threading.Lock()
        self.backend = CheckpointServer(self.checkpoint, self.settings)
        self.backend.start()

    def solve(self, task, sandbox=None):
        validate_task(task, getattr(self, "plan", None), sandbox)
        with self.lock:
            # PolicyServer binds each response to this owned, loaded backend.
            # Published paths are resolved when loading; samples use that instance.
            return run_episode(
                task,
                self.plan,
                self.settings,
                self.backend,
                native_name=self.native_name,
                execution_id=self.execution_id,
            )

    def teardown(self):
        backend = getattr(self, "backend", None)
        if backend is not None:
            backend.close()

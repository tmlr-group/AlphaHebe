"""Hebe-owned prompt bundles exposed through Diana's existing Agent registry."""

from __future__ import annotations

import hashlib
import tempfile
from contextlib import suppress
from pathlib import Path

from alphadiana.harness.base import Agent
from alphadiana.harness.registry import register_agent

from alphahebe.integrations.diana._internal.harness_hooks import pi_prompt_extension
from alphahebe.integrations.diana.runtime.native import native_harness, validate_target_config

AGENT_NAME = "hebe_prompt_harness"
OPENCODE_AGENT = "hebe-prompt"
_OWNED_TARGET_FIELDS = {
    "_execution_id",
    "api_key",
    "candidate_root",
    "candidate_entry",
    "candidate_digest",
    "candidate_system_prompt",
    "training",
    "tool_session",
}


def validate_prompt_target(agent):
    settings = agent["config"]
    if _OWNED_TARGET_FIELDS & settings.keys():
        raise ValueError("Prompt harness owns candidate files, credentials and execution bindings")
    if agent["name"] == "pi" and settings.get("runtime", "podman") in {"podman", "process"}:
        validate_target_config(agent)
    elif (
        agent["name"] == "opencode"
        and not settings.get("runtime")
        and settings.get("controller_mode", "host") == "host"
    ):
        if (
            settings.get("persistent_memory")
            or {"agent", "agent_md_path", "agent_md_content"} & settings.keys()
        ):
            raise ValueError("The prompt bundle owns OpenCode's agent and requires fresh sessions")
        validate_target_config(agent)
    else:
        raise ValueError("Packaged prompts require Pi Podman/process or OpenCode host CLI")


def _native_prompt(target, text):
    if target == "pi":
        return pi_prompt_extension(text)
    if target == "opencode":
        return "---\ndescription: Hebe solver\nmode: primary\n---\n" + text + "\n" if text else ""
    raise ValueError("Unsupported prompt bundle target")


def _sha256(content):
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def package_prompt(agent, text):
    """Bind an immutable native package digest to the existing solver configuration."""
    return {
        "name": AGENT_NAME,
        "version": agent["version"],
        "config": {
            "target": agent["name"],
            "settings": agent["config"],
            "prompt": text,
            "package_sha256": _sha256(_native_prompt(agent["name"], text)),
        },
    }


def package_prompt_slot(agent, text):
    """A mutable text table compiled into a trusted candidate.ts extension."""
    return {
        "name": AGENT_NAME,
        "version": agent["version"],
        "config": {
            "target": agent["name"],
            "settings": agent["config"],
            "prompt": text,
            "edit_route": "candidate_ts",
        },
    }


@register_agent(AGENT_NAME)
class PackagedPromptAgent(Agent):
    """Only a trusted renderer can produce executable material from the text slot."""

    name = AGENT_NAME

    def __init__(self):
        self._delegate = None
        self._workspace = None
        self._package_sha256 = None

    def setup(self, config):
        if set(config) - {
            "target",
            "settings",
            "prompt",
            "package_sha256",
            "api_key",
            "_execution_id",
            "edit_route",
        }:
            raise ValueError("Unsupported prompt bundle configuration")
        target = config["target"]
        text = config["prompt"]
        if not isinstance(text, str) or "\0" in text or len(text.encode("utf-8")) > 65536:
            raise ValueError("Prompt bundle requires at most 65536 bytes of UTF-8 text")
        rendered = _native_prompt(target, text)
        slot_route = config.get("edit_route") == "candidate_ts"
        expected_digest = _sha256(rendered) if slot_route else config["package_sha256"]
        if _sha256(rendered) != expected_digest:
            raise ValueError("Native prompt package digest mismatch")
        settings = dict(config["settings"])
        validate_prompt_target({"name": target, "config": settings})
        if "api_key" in config:
            settings["api_key"] = config["api_key"]
        try:
            if target == "pi":
                from alphadiana.harness.pi.agent import PiAgent

                self._workspace = tempfile.TemporaryDirectory(prefix="hebe-pi-prompt-")
                root = Path(self._workspace.name).resolve()
                root.chmod(0o755)
                entry = root / ("candidate.ts" if slot_route else "prompt-overlay.mjs")
                entry.write_text(rendered, encoding="utf-8")
                entry.chmod(0o644)
                settings.update(
                    candidate_root=str(root),
                    candidate_entry=entry.name,
                    candidate_digest=native_harness().tree_digest(root),
                )
                if "_execution_id" in config:
                    settings["_execution_id"] = config["_execution_id"]
                self._delegate = PiAgent()
            else:
                from alphadiana.harness.opencode.agent import OpenCodeAgent

                if rendered:
                    settings.update(agent=OPENCODE_AGENT, agent_md_content=rendered)
                self._delegate = OpenCodeAgent()
            self._delegate.version = self.version
            self._delegate.setup(settings)
            self._package_sha256 = expected_digest
        except BaseException:
            with suppress(Exception):
                self.teardown()
            raise

    def solve(self, task, sandbox=None):
        if task.ground_truth is not None:
            raise PermissionError("Packaged harnesses only receive public task data")
        if sandbox is not None:
            raise ValueError("Packaged harnesses own their task runtime")
        if self._delegate is None:
            raise RuntimeError("Prompt bundle is not loaded")
        return self._delegate.solve(task)

    def execution_identity(self):
        resolve = getattr(self._delegate, "execution_identity", None)
        return {"package_sha256": self._package_sha256, "delegate": resolve() if resolve else None}

    def teardown(self):
        try:
            if self._delegate is not None:
                self._delegate.teardown()
        finally:
            self._delegate = None
            self._package_sha256 = None
            if self._workspace is not None:
                self._workspace.cleanup()
                self._workspace = None

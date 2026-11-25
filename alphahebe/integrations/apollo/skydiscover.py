"""Bind Apollo's public workspace-tool service to the matched Pi experiment."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

TOOL_IDS = ("read", "write", "edit", "bash", "grep", "find", "ls", "python_execute")
MAX_TOOL_CALLS = 16
APOLLO_REVISION = "09c6397d8ed2ef98b79f437f904c767f729f0c3f"
MCP_MODULE = "alphaapollo.reasoning.agents.external.bridge.mcp_server"

_MEASURE = """
import importlib
import json
from alphacore.identity import measure_package
from importlib.metadata import version

packages = {}
for name in ("alphaapollo", "alphacore"):
    measured = measure_package(importlib.import_module(name), name)
    packages[name] = {
        "sha256": measured["package_sha256"],
        "verified": measured["install_kind"] == "wheel" and measured["record_verified"],
        "version": version(name),
    }
print(json.dumps(packages))
"""


class ApolloPiTools:
    """Identify the exact provider and build a task-scoped, bounded MCP declaration."""

    def __init__(self, recipe):
        if not isinstance(recipe, dict) or set(recipe) != {"python", "package_sha256"}:
            raise ValueError("apollo_pi requires exactly python and package_sha256")
        python = Path(recipe["python"])
        if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError("Apollo MCP Python must be an absolute installed executable")
        self.python = str(python)
        result = subprocess.run(
            [self.python, "-I", "-c", _MEASURE],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        packages = json.loads(result.stdout)
        apollo = packages["alphaapollo"]
        if (
            not apollo["verified"]
            or apollo["version"] != "4.0.0.dev0"
            or apollo["sha256"] != recipe["package_sha256"]
            or not packages["alphacore"]["verified"]
        ):
            raise ValueError("Apollo MCP provider does not match the approved wheel bytes")
        self.identity = {
            "revision": APOLLO_REVISION,
            "packages": packages,
            "tool_ids": TOOL_IDS,
            "max_calls": MAX_TOOL_CALLS,
        }

    def session(self, workspace):
        return {
            "server": {
                "command": self.python,
                "args": [
                    "-I",
                    "-m",
                    MCP_MODULE,
                    "--tools",
                    ",".join(TOOL_IDS),
                    "--max-tool-calls",
                    str(MAX_TOOL_CALLS),
                    "--timeout-s",
                    "600",
                    "--max-observation-stream-bytes",
                    "8192",
                ],
                "cwd": str(workspace),
            },
            "tool_ids": list(TOOL_IDS),
            "allow_candidate_extensions": True,
            "max_calls": MAX_TOOL_CALLS,
            "call_timeout_s": 610,
        }

    @staticmethod
    def check_receipt(metadata):
        receipt = metadata.get("mcp_tool_session", {})
        count = receipt.get("actual_calls")
        if (
            receipt.get("status") != "closed"
            or receipt.get("client_ready") is not True
            or receipt.get("tool_ids") != list(TOOL_IDS)
            or receipt.get("max_calls") != MAX_TOOL_CALLS
            or type(count) is not int
            or not 0 <= count <= MAX_TOOL_CALLS
        ):
            raise RuntimeError("Pi did not return the trusted Apollo MCP session receipt")

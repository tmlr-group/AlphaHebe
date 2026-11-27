"""Bind an explicitly selected Apollo workspace-tool service to a fixed Pi solver."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path

TOOL_IDS = ("read", "write", "edit", "bash", "grep", "find", "ls", "python_execute")
MCP_MODULE = "alphaapollo.reasoning.agents.external.bridge.mcp_server"

_MEASURE = """
import importlib
import json
from alphacore.identity import measure_package
from importlib.metadata import version
import mcp  # Required by the selected stdio tool service, never by ordinary Hebe imports.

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

    def __init__(self, recipe, *, max_calls=16, timeout_s=600):
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("Apollo tool budget must be a positive integer")
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Apollo tool timeout must be positive and finite")
        self.max_calls, self.timeout_s = max_calls, timeout_s
        if not isinstance(recipe, dict) or set(recipe) != {"python", "package_sha256"}:
            raise ValueError("apollo_pi requires exactly python and package_sha256")
        python = Path(recipe["python"])
        if not python.is_absolute() or not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError("Apollo MCP Python must be an absolute installed executable")
        self.python = str(python)
        try:
            result = subprocess.run(
                [self.python, "-I", "-c", _MEASURE],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(
                "Apollo wheel environment must provide Core and the Apollo [mcp] extra"
            ) from error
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
            "packages": packages,
            "tool_ids": TOOL_IDS,
            "max_calls": self.max_calls,
            "timeout_s": self.timeout_s,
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
                    str(self.max_calls),
                    "--timeout-s",
                    str(self.timeout_s),
                    "--max-observation-stream-bytes",
                    "8192",
                ],
                "cwd": str(workspace),
            },
            "tool_ids": list(TOOL_IDS),
            "allow_candidate_extensions": False,
            "max_calls": self.max_calls,
            "call_timeout_s": self.timeout_s + 10,
        }

    def check_receipt(self, metadata):
        receipt = metadata.get("mcp_tool_session", {})
        count = receipt.get("actual_calls")
        if (
            receipt.get("status") != "closed"
            or receipt.get("client_ready") is not True
            or receipt.get("tool_ids") != list(TOOL_IDS)
            or receipt.get("max_calls") != self.max_calls
            or type(count) is not int
            or not 0 <= count <= self.max_calls
        ):
            raise RuntimeError("Pi did not return the trusted Apollo MCP session receipt")

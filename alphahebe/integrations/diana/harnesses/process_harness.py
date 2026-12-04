"""AlphaDiana plugin for trusted JSON-stdio source harnesses.

Process separation and workspace cleanup are not an OS security sandbox.
Untrusted generated programs require a separately configured sandbox integration.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

from alphadiana.harness.base import Agent, AgentResponse
from alphadiana.harness.registry import AgentRegistry


class SourceProcessAgent(Agent):
    name = "alphahebe_source_process"

    def setup(self, config: dict) -> None:
        if config.get("trusted_source") is not True:
            raise PermissionError("Local source execution requires explicit trusted_source=true")
        self.config = config
        self.workspace = Path(config["workspace"]).resolve(strict=True)
        if not isinstance(config["argv"], list) or not config["argv"]:
            raise ValueError("Source harness requires an explicit argv")

    def solve(self, task, sandbox=None) -> AgentResponse:
        if sandbox is not None:
            raise ValueError(
                "This plugin is local-only; do not silently ignore a requested sandbox"
            )
        if task.ground_truth is not None:
            raise ValueError("Source harness must receive a public task projection")
        public = {"task_id": task.task_id, "problem": task.problem, "metadata": task.metadata}
        environment = {
            key: value
            for key, value in os.environ.items()
            if key
            in {
                "PATH",
                "LANG",
                "LC_ALL",
                "SYSTEMROOT",
            }
        }
        # The source child stays in the evaluator's process group so the outer
        # deadline can terminate all descendants, not just the evaluator process.
        started = time.monotonic()
        result = subprocess.run(
            self.config["argv"],
            cwd=self.workspace,
            input=json.dumps(public),
            capture_output=True,
            text=True,
            env=environment,
            timeout=float(self.config["timeout_seconds"]),
            check=True,
        )
        response = json.loads(result.stdout)
        if not isinstance(response, dict) or "answer" not in response:
            raise ValueError("Source harness must return a JSON object with answer")
        return AgentResponse(
            answer=response["answer"],
            raw_output=result.stdout,
            trajectory=response.get("trajectory", []),
            token_usage=response.get("token_usage", {}),
            wall_time_sec=time.monotonic() - started,
            finish_reason="stop",
        )


AgentRegistry.register(SourceProcessAgent.name, SourceProcessAgent)

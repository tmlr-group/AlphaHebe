"""Scripted optimizer for real pipeline process tests; never a model-quality oracle."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import psutil

from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult


class Session:
    identity = {"backend": "scripted-job-lifecycle-fixture"}

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        root = Path(__file__).parent
        options = json.loads((root / "options.json").read_text())
        with (root / "calls").open("a") as stream:
            stream.write("optimizer\n")
        process = psutil.Process()
        descendants = []
        if options["mode"] == "block":
            descendant = subprocess.Popen(
                [sys.executable, "-I", "-B", "-c", "import threading; threading.Event().wait()"],
                stdin=subprocess.DEVNULL,
            )
            descendants.append(descendant.pid)
        (root / "started.tmp").write_text(
            json.dumps(
                {
                    "pipeline": os.getpid(),
                    "guardian": process.ppid(),
                    "supervisor": process.parent().ppid(),
                    "descendants": descendants,
                }
            )
        )
        (root / "started.tmp").replace(root / "started.json")
        if options["mode"] == "block":
            threading.Event().wait(60)
            raise RuntimeError("test fixture was not cancelled")
        if options["mode"] == "fail":
            raise ValueError("scripted optimizer failed")
        handlers = {tool.name: tool.handler for tool in tools}
        handlers["evaluate_candidate"]({"candidate_id": "baseline"})
        step = handlers["begin_parent_iteration"]({"parent_id": "baseline"})
        diagnosis = handlers["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Baseline distance was measured",
                "hypothesis": "Use the public target",
                "proposed_change": "Change x",
                "validation_plan": "Measure the raw objective",
            }
        )["diagnosis_id"]

        def files(x):
            return {
                "agent.json": json.dumps(
                    {
                        "name": "numeric-demo",
                        "version": "1",
                        "config": {"x": x},
                    }
                )
            }

        candidate = handlers["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": files(2),
                "diagnosis_id": diagnosis,
                "rationale": "Measured hypothesis",
            }
        )["candidate_id"]
        handlers["evaluate_candidate"]({"candidate_id": candidate})
        for x in (3, 4):
            candidate = handlers["revise_candidate"](
                {
                    "candidate_id": candidate,
                    "files": files(x),
                    "rationale": "Measured revision",
                }
            )["candidate_id"]
            handlers["evaluate_candidate"]({"candidate_id": candidate})
        assert handlers["begin_iteration"]({})["reason"] == "max_iterations"
        return OptimizerSessionResult("done", {}, (), self.identity)


def create():
    return Session()

"""Verify AFlow recovery against actual Diana harness evaluations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.optimization.methods.text.aflow.runtime import AFlowGraphUtils
from alphahebe.runs import RunRepository


class FixedProposal:
    run_identity = {"provider": "aflow-resume-acceptance-proposal-v1"}

    def __init__(self, child):
        self.child = child
        self.calls = 0

    def propose(self, messages):
        if "protected-promotion" in json.dumps(messages):
            raise ValueError("Promotion material reached AFlow")
        self.calls += 1
        return (
            "<modification>Follow the public arithmetic task.</modification>"
            f"<graph>{json.dumps(self.child)}</graph><prompt></prompt>"
        )


def evaluation(task, question, answer):
    return {
        "configuration": {
            "benchmark_name": "custom",
            "benchmark_config": {"problems": [{"id": task, "problem": question, "answer": answer}]},
            "scorer_name": "numeric",
            "scorer_config": {"tolerance": 0},
            "task_retries": 0,
        },
        "credential_env": {"api_key": "DIANA_LOCAL_API_KEY"},
    }


def interrupt_after_reflection(*args):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aflow-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700)
    port = int(os.environ.get("HEBE_ACCEPTANCE_MODEL_PORT", "18950"))
    harness = {
        "runtime": "podman",
        "image": "sha256:32f520010ac9aeed49607d18495477cc79ec0e4bd096fd146f7381cc230159a0",
        "model": "qwen3.8-27b-fp8",
        "api_base": f"http://host.containers.internal:{port}/v1",
        "timeout": 120,
        "max_tokens": 768,
        "max_turns": 3,
        "context_window": 16384,
    }
    agent = {"name": "pi", "version": "mac-qwen-fp8"}
    baseline = {
        **agent,
        "config": {
            **harness,
            "system_prompt": "Always answer with exactly the digit 0, regardless of the question.",
        },
    }
    child = {
        **agent,
        "config": {
            **harness,
            "system_prompt": "Solve the arithmetic task. Return just the integer.",
        },
    }
    config = {
        "method": "aflow",
        "artifact": {"kind": "configuration", "agent": baseline},
        "search": evaluation("public-search", "What is 8 + 3? Answer only with the number.", "11"),
        "promotion": evaluation(
            "protected-promotion", "What is 7 + 5? Answer only with the number.", "12"
        ),
        "optimizer": {
            "root": str(args.aflow_root.resolve()),
            "mutable_paths": [["config", "system_prompt"]],
            "rounds": 1,
            "validation_rounds": 1,
        },
        "max_trials": 2,
    }
    output = args.output / "run"
    write_json(args.output / "configuration.json", config)
    proposer = FixedProposal(child)
    with patch.object(AFlowGraphUtils, "write_graph_files", interrupt_after_reflection):
        try:
            run(config, output, reflection=proposer)
        except KeyboardInterrupt:
            pass
        else:
            raise RuntimeError("Expected interrupted AFlow run")
    repository = RunRepository(output / "history")
    before = [e.execution_id for e in repository.list_executions("aflow")]
    if len(before) != 1 or proposer.calls != 1:
        raise RuntimeError("Unexpected interrupted state")
    resumed = run(config, output, resume=True, reflection=proposer)
    executions = repository.list_executions("aflow")
    if (
        proposer.calls != 1
        or len(executions) != 4
        or executions[0].execution_id != before[0]
        or any(e.status != "complete" for e in executions)
    ):
        raise RuntimeError("AFlow failed to reuse completed work")
    journals = sorted((output / "private").glob("*-calls.json"))
    before_replay = [digest(json.loads(path.read_text())) for path in journals]
    if (
        run(config, output, resume=True, reflection=proposer) != resumed
        or proposer.calls != 1
        or repository.list_executions("aflow") != executions
        or [digest(json.loads(path.read_text())) for path in journals] != before_replay
    ):
        raise RuntimeError("Completed replay changed the execution or call ledger")
    write_json(
        args.output / "acceptance.json",
        {
            "interrupted_after": {"completed_search_executions": before, "proposal_calls": 1},
            "result": resumed,
            "executions": [
                {"id": e.execution_id, "authority": e.envelope["authority"], "status": e.status}
                for e in executions
            ],
            "proposal_calls_after_resume_and_replay": proposer.calls,
            "complete_replay_added_executions": 0,
            "journals": dict(zip((path.name for path in journals), before_replay, strict=True)),
        },
    )


if __name__ == "__main__":
    main()

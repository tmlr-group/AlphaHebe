"""Public constructed multi-module harness acceptance, not a quality benchmark.

A real Pi optimizer edits workflow and tool implementation files. Candidates run
only in restricted containers; the independent host scorer is never exported.
This Python runtime is one adapter, not a restriction on target harnesses/models.
"""

import argparse
import json
import operator
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.bindings.source import SourceTree, SourceWorkspaceMaterializer
from alphahebe.integrations.bindings.target_workspace import TargetWorkspace
from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.integrations.diana.runtime.container_program import (
    ContainerProgramConfig,
    DockerPythonRunner,
)
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.methods.agent.gepa import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.runs import RunRepository
from alphahebe.runs.search_journal import SearchJournal

SEED = {
    "main.py": "from workflow import execute\ndef solve(request):\n    return execute(request)\n",
    "workflow.py": (
        "from tools import apply\ndef execute(request):\n"
        "    value = request['start']\n    trace = []\n"
        "    for step in request['steps'][:1]:\n"
        "        value = apply(step['op'], value, step['value'])\n"
        "        trace.append(step['op'])\n"
        "    return {'value': value, 'trace': trace}\n"
    ),
    "tools.py": "def apply(op, a, b):\n    return a + b\n",
}
TRAIN = (
    {"start": 2, "steps": [{"op": "add", "value": 3}, {"op": "multiply", "value": 4}]},
    {"start": 5, "steps": [{"op": "multiply", "value": 2}, {"op": "subtract", "value": 3}]},
    {"start": 9, "steps": [{"op": "subtract", "value": 2}, {"op": "add", "value": 1}]},
)
# Not exposed in optimizer feedback. This is still a constructed mechanism test.
VERIFY = (
    {
        "start": 11,
        "steps": [
            {"op": "multiply", "value": 3},
            {"op": "subtract", "value": 7},
            {"op": "add", "value": 2},
        ],
    },
)


def expected(request):
    value = request["start"]
    for step in request["steps"]:
        operand = step["value"]
        value = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul}[
            step["op"]
        ](value, operand)
    return value


class Collect:
    def __init__(self, adapter, runner, rows, output):
        self.adapter, self.runner, self.rows, self.output = adapter, runner, rows, output
        self.identity = {
            "runtime": runner.identity,
            "inputs": digest(rows),
            "scorer": "constructed-integer-arithmetic-v1",
        }
        self.records = {}

    def collect(self, version, candidate_id, *, timeout_s=None):
        # Each bounded container call has its own deadline; reject insufficient
        # outer budgets rather than pretend the callback can be force-cancelled.
        if timeout_s is not None and timeout_s < len(self.rows) * 30:
            raise ValueError("Insufficient outer budget for bounded container calls")
        deadline = Deadline(timeout_s)
        tree = self.adapter.read_config(version)
        files = {name: value.decode() for name, value in tree.files.items()}
        observations, scores = [], []
        for request in self.rows:
            deadline.kwargs()
            result = self.runner.run(
                files, entrypoint="main.py", function="solve", public_input=request
            )
            if result.candidate_error:
                raise RuntimeError(result.candidate_error)
            value = result.value
            # Trace is evidence only, never trusted as a correctness signal.
            valid = (
                isinstance(value, dict)
                and type(value.get("value")) is int
                and value["value"] == expected(request)
            )
            scores.append(float(valid))
            observations.append(
                {"input": request, "expected": expected(request), "execution": asdict(result)}
            )
        record = {"artifact_digest": version.artifact_digest, "observations": observations}
        path = self.output / f"{digest([candidate_id, version.artifact_digest])}.json"
        write_json(path, record)
        # Daemon setup/cleanup has its own bounded calls. Detect a late return
        # rather than accept an observation outside the trial's outer budget.
        deadline.kwargs()
        self.records[candidate_id] = record
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=version.artifact_digest,
            execution_digest=digest(record),
            evaluator_digest=digest(self.identity),
            score=sum(scores) / len(scores),
            rewards=tuple(scores),
            trajectory_path=str(path),
            trajectory_refs=(str(path),),
            cost=ExecutionCost(tool_calls=len(scores)),
        )

    def feedback(self, evidence):
        return self.records[evidence.candidate_id]


def run(args):
    output = args.output.resolve()
    SourceWorkspaceMaterializer.validate_export_location(output)
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    backend = DockerPythonRunner(ContainerProgramConfig(image=args.image, timeout_seconds=20))
    backend.preflight()
    runner = DockerSourceRunner(backend)
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider=args.provider,
            model=args.model,
            sdk_path=args.sdk_path,
            codex_auth_file=args.codex_auth_file,
            thinking_level="low",
            timeout_seconds=600,
        )
    )
    session.preflight()
    repository = RunRepository(output / "history")
    run_id = "source-modules"
    revision = digest(SEED)[:40]
    workspace = TargetWorkspace(
        revision, ("workflow.py", "tools.py"), ("main.py",), "main.py", "solve"
    )
    policy = workspace.materializer().policy
    adapter = SourceArtifactAdapter(repository, run_id, revision=revision, policy=policy)
    identity = {
        "runtime": runner.identity,
        "optimizer": session.identity,
        "seed": digest(SEED),
        "method": args.method,
        "iterations": args.iterations,
    }
    repository.create_run(run_id, identity)
    snapshot = workspace.snapshot(SourceTree(revision, {p: s.encode() for p, s in SEED.items()}))
    baseline = adapter.seed(snapshot)
    leaves = [Collect(adapter, runner, (row,), output / "search") for row in TRAIN]
    rows = {str(i): (leaf, leaf.feedback) for i, leaf in enumerate(leaves)}
    collector = TaskBatchCollector({"train": rows, "selection": rows}, identity=identity)
    journal = SearchJournal(output / "method.json", identity)
    optimizer = AgentWorkflowOptimizer(
        method=args.method,
        session=session,
        artifact_adapter=workspace.adapter(),
        read_only_context=workspace.context(snapshot),
        objective=(
            "Repair this public arithmetic target harness. main.py is fixed and calls "
            "workflow.execute(request). request contains integer start and an ordered "
            "list steps of {op, value}. Apply ALL operations in order. Supported ops "
            "are add, subtract, multiply. Keep routing/looping in workflow.py and "
            "arithmetic implementation in tools.py, called by workflow. Return "
            "{value: integer, trace: list of operation names}. Fix general logic, "
            "not example lookup. Both allowed modules may change; the evaluator, "
            "entrypoint and execution privileges may not change. No network or "
            "host filesystem access. Training examples and answers are allowed "
            "reflection feedback; private promotion examples are not accessible."
        ),
        feedback=collector.feedback,
        feedback_identity=collector.identity,
        gepa_config=GEPASearchConfig(tuple(rows), tuple(rows), 3, module_selector="all"),
        journal=journal,
        trial_timeout_s=300,
    )
    promotion = Collect(adapter, runner, VERIFY, output / "promotion")
    result = WorkflowOptimizationController(
        optimizer,
        adapter,
        budget=TrialBudget(1 + args.iterations * 3),
        mutation_policy=policy,
        search_collector=collector,
        promotion_collector=promotion,
        repository=repository,
        run_id=run_id,
    ).run(baseline)
    write_json(output / "result.json", result.to_record())
    selected = adapter.read_config(result.selected_version)
    changed = [p for p in SEED if selected.files[p].decode() != SEED[p]]
    summary = {
        "reason": result.reason,
        "promoted": result.promoted,
        "changed": changed,
        "selected_digest": result.selected_version.artifact_digest,
        "baseline_score": result.incumbent.score if result.incumbent else None,
        "candidate_score": result.candidate.score if result.candidate else None,
    }
    write_json(output / "summary.json", summary)
    if not result.promoted or set(changed) != {"workflow.py", "tools.py"}:
        raise RuntimeError("Real run did not accept both module edits; inspect retained evidence")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--provider", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sdk-path", type=Path, required=True)
    parser.add_argument("--codex-auth-file", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--method", choices=("gepa", "auto"), default="gepa")
    print(json.dumps(run(parser.parse_args()), indent=2))

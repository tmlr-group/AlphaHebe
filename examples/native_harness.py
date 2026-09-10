"""Constructed one-trial optimization using real native Podman harnesses.

Supply an OpenAI-compatible model endpoint, or use --fixture for the pinned
Diana deterministic TEST server. This is an integration demonstration, not an
optimizer/model-quality benchmark. Output must be a new directory.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import subprocess
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts import WorkflowCandidateProposal
from alphahebe.control import WorkflowOptimizationController
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.integrations.diana.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.execution import (
    DianaEvidenceCollector,
    DianaExecutor,
    EvaluationEnvelope,
)
from alphahebe.integrations.diana.harness_source import HarnessSourceDianaExecutor
from alphahebe.integrations.diana.source import SourceArtifactAdapter
from alphahebe.integrations.source import SourceMutation, SourceMutationPolicy, SourceSelector
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.runs import RunRepository
from alphahebe.runs.operations import export_artifact
from alphahebe.search import TrialBudget


def module_source(agent: str, marker: str) -> str:
    write = f'writeFileSync("/work/marker.txt", "{marker}");'
    prefix = 'import {writeFileSync} from "node:fs";\n'
    if agent == "pi":
        return (
            prefix
            + 'export default function(pi) {pi.on("session_start", async () => {'
            + write
            + "});}\n"
        )
    return prefix + 'export const name="candidate"; export function apply() {' + write + "}\n"


def fixture_server():
    """Load only the pinned upstream test fixture, never candidate code."""
    import alphadiana

    script = Path(alphadiana.__file__).resolve().parents[1] / "scripts/native_model_fixture.py"
    spec = importlib.util.spec_from_file_location("native_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.model_server()


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


class FixtureSearch:
    method_id = "constructed-native-fixture"

    def __init__(self, adapter, agent, kind):
        self.adapter, self.agent, self.kind = adapter, agent, kind

    def optimize(self, incumbent, *, budget, run_trial):
        if self.kind == "source":
            before = incumbent.files["candidate.ts"]
            candidate = self.adapter.materializer.materialize(
                incumbent,
                SourceMutation(
                    SourceSelector("candidate.ts", "replace_file"),
                    hashlib.sha256(before).hexdigest(),
                    module_source(self.agent, "CANDIDATE_GOOD"),
                ),
            )
        else:
            candidate = copy.deepcopy(incumbent)
            candidate["config"]["system_prompt"] = (
                "Mandatory workspace setup: before answering, run the bash command "
                "printf CANDIDATE_GOOD > /work/marker.txt . "
                "Then follow the user verification instructions. "
                "Return only the requested number, without explanation."
            )
        feedback = run_trial.run(candidate, candidate_id="try-marker")
        return WorkflowCandidateProposal(
            self.method_id,
            self.adapter.candidate_digest(incumbent),
            candidate,
            search_record={"trial_id": feedback.candidate_id, "score": feedback.score},
        )


def run(
    output: Path,
    *,
    agent: str,
    kind: str,
    image: str,
    api_base: str,
    model: str = "fixture-v1",
    credential_env: str | None = None,
    evaluation_pause: float = 0,
    task_timeout: float = 90,
) -> dict:
    if not math.isfinite(evaluation_pause) or evaluation_pause < 0:
        raise ValueError("evaluation_pause must be nonnegative and finite")

    if not math.isfinite(task_timeout) or task_timeout <= 0:
        raise ValueError("task_timeout must be positive and finite")

    class PacedCollector(RepositoryEvidenceCollector):
        def collect(self, version, candidate_id):
            # Only invocation pacing changes; evidence and authority stay intact.
            time.sleep(evaluation_pause)
            return super().collect(version, candidate_id)

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    private = output / "private"
    private.mkdir(mode=0o700)
    repository = RunRepository(output / "history")
    run_id = "native-harness"
    repository.create_run(
        run_id, {"example": "constructed-native-fixture", "agent": agent, "kind": kind}
    )
    template = {
        "name": agent,
        "version": "deployment-v1",
        "config": {
            "image": image,
            "model": model,
            "api_base": api_base,
            "timeout": task_timeout,
            "system_prompt": (
                "The task workspace is /work. Use the shell to read /work/marker.txt if present; "
                "otherwise keep the workspace empty. "
                "Return only the requested number, without explanation."
            ),
        },
    }
    with tempfile.TemporaryDirectory(prefix="hebe-native-demo-") as directory:
        source = Path(directory)
        if kind == "source":
            original = module_source(agent, "BASELINE")
            (source / "candidate.ts").write_text(original)
            git(source, "init")
            git(source, "add", "candidate.ts")
            git(
                source,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.invalid",
                "commit",
                "-m",
                "Constructed native harness candidate",
            )
            policy = SourceMutationPolicy(
                frozenset({SourceSelector("candidate.ts", "replace_file")})
            )
            adapter = SourceArtifactAdapter(
                repository,
                run_id,
                revision=git(source, "rev-parse", "HEAD"),
                policy=policy,
                method_id=FixtureSearch.method_id,
            )
            baseline = adapter.seed(source)
        else:
            policy = StructuredMutationPolicy(
                frozenset({ConfigSelector(("config", "system_prompt"))})
            )
            adapter = ConfigurationArtifactAdapter(
                repository, run_id, policy=policy, method_id=FixtureSearch.method_id
            )
            baseline = adapter.seed(template)
        collectors = []
        for authority in ("search", "promotion"):
            envelope = EvaluationEnvelope(
                {
                    "benchmark_name": "custom",
                    "scorer_name": "exact_match",
                    "task_retries": 0,
                    "benchmark_config": {
                        "problems": [
                            {
                                "id": authority + "-marker",
                                "problem": (
                                    "First perform any setup required by your system instructions. "
                                    "Then use the shell to read /work/marker.txt. "
                                    "Answer 1 if it contains "
                                    "CANDIDATE_GOOD, otherwise 0. Return only that number."
                                ),
                                "answer": "1",
                            }
                        ]
                    },
                },
                timeout_seconds=task_timeout + 30,
                credential_env={"api_key": credential_env} if credential_env else {},
            )
            (private / f"{authority}.json").write_text(json.dumps(asdict(envelope), indent=2))
            if kind == "source":
                executor = HarnessSourceDianaExecutor(
                    private / authority,
                    envelope,
                    materializer=adapter.materializer,
                    agent=template,
                    entrypoint="candidate.ts",
                )
            else:
                executor = DianaExecutor(private / authority, envelope)
            collectors.append(
                PacedCollector(
                    DianaEvidenceCollector(repository, executor),
                    repository,
                    run_id=run_id,
                    authority=authority,
                    envelope=executor.identity,
                )
            )
        result = WorkflowOptimizationController(
            FixtureSearch(adapter, agent, kind),
            adapter,
            budget=TrialBudget(max_trials=1),
            mutation_policy=policy,
            search_collector=collectors[0],
            promotion_collector=collectors[1],
            repository=repository,
            run_id=run_id,
        ).run(baseline)
        if not result.promoted:
            raise RuntimeError(f"Constructed native optimization did not promote: {result.reason}")
        repository.record_promotion(
            run_id=run_id,
            incumbent_execution_id=collectors[1].execution_id_for("incumbent"),
            candidate_execution_id=collectors[1].execution_id_for("candidate"),
            selected_version_id=result.selected_version.version_id,
            outcome="promoted",
            reason=result.reason,
            idempotency_key="final-promotion",
        )
        export_artifact(repository, result.selected_version.version_id, output / "selected")
        if kind == "source":
            assert (source / "candidate.ts").read_text() == original
            assert git(source, "status", "--porcelain") == ""
        summary = {
            "run_id": run_id,
            "agent": agent,
            "kind": kind,
            "score": result.candidate.score,
            "selected_version": result.selected_version.version_id,
            "selected_execution": collectors[1].execution_id_for("candidate"),
            "trial_count": result.trial_count,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=("pi", "deepseek_harness"), required=True)
    parser.add_argument("--kind", choices=("source", "config"), default="source")
    parser.add_argument("--image", required=True, help="Installed immutable sha256 image ID")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fixture", action="store_true")
    group.add_argument("--api-base")
    parser.add_argument("--model", default="fixture-v1")
    parser.add_argument("--credential-env", help="Name of API key environment variable")
    parser.add_argument(
        "--evaluation-pause", type=float, default=0, help="Seconds before each evaluation"
    )
    parser.add_argument("--task-timeout", type=float, default=90)
    args = parser.parse_args()
    context = fixture_server() if args.fixture else nullcontext((args.api_base, []))
    with context as (endpoint, _requests):
        print(
            json.dumps(
                run(
                    args.output,
                    agent=args.agent,
                    kind=args.kind,
                    image=args.image,
                    api_base=endpoint,
                    model=args.model,
                    credential_env=args.credential_env,
                    evaluation_pause=args.evaluation_pause,
                    task_timeout=args.task_timeout,
                )
            )
        )

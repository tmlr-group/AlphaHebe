"""Real Hebe control/history with constructed solver receipts; no model services."""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pytest

from alphahebe._internal.json_file import write_json
from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.diana.benchmarks.math_round import MathRoundBenchmark
from alphahebe.integrations.diana.optimization.math_evolution import MathEvolutionExecutor
from alphahebe.integrations.diana.optimization.optimize import run, validate_public_search
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import DianaExecutor
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal


def source(tmp_path):
    root = tmp_path / "harness"
    root.mkdir()
    (root / "candidate.ts").write_text("export default function () {}\n")
    for args in (
        ["init", "-q"],
        ["add", "."],
        [
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    return root, revision


def configuration(tmp_path, rounds=10):
    root, revision = source(tmp_path)
    return {
        "method": "meta_harness",
        "max_trials": 10,
        "solution_rounds": rounds,
        "acceptance": {"promotion": "disabled"},
        "artifact": {
            "kind": "source",
            "workspace": str(root),
            "revision": revision,
            "entrypoint": "candidate.ts",
            "agent": {
                "name": "pi",
                "version": "1.5.0",
                "config": {
                    "image": "sha256:" + "a" * 64,
                    "model": "fixture",
                    "api_base": "https://fixture.example/v1",
                },
            },
        },
        "search": {
            "configuration": {
                "benchmark_name": "evox_problems",
                "scorer_name": "evox_problems",
                "benchmark_config": {
                    "problems": [{"id": "fixture", "path": "benchmarks/math/fixture"}]
                },
                "num_samples": 1,
                "task_retries": 0,
            },
            "timeout_seconds": None,
        },
        "optimizer": {
            "iterations": 9,
            "objective": "Improve fixture guidance",
            "proposer": {
                "kind": "codex",
                "model": "gpt-6.1-terra",
                "base_url": "https://responses.example/v1",
                "max_model_calls": 20,
                "output_tokens": 32768,
            },
        },
    }


def full_bundle(config):
    root = Path(config["artifact"]["workspace"])
    (root / "candidate.ts").rename(root / "extension.ts")
    (root / "system.md").write_text("")
    (root / "harness.json").write_text(
        json.dumps(
            {
                "schema": "diana.pi-harness-bundle.v1",
                "extension": "extension.ts",
                "system_prompt": "system.md",
                "system_prompt_mode": "append",
            }
        )
    )
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "bundle",
        ],
        check=True,
    )
    config["artifact"].update(
        entrypoint="harness.json",
        edit_scope="full_harness",
        revision=subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
    )


class Proposer:
    identity = {"fixture": "bounded-codex"}

    def __init__(self, **settings):
        self.settings = settings
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        assert "PRIVATE_SENTINEL" not in str(request)
        files = {"candidate.ts": f"export default function () {{ /* {request.iteration} */ }}\n"}
        if request.frontier.get("edit_scope") == "full_harness":
            files = dict(request.population["baseline"])
            files["system.md"] = f"Improved guidance {request.iteration}."
            files["helper.mjs"] = f"export const iteration = {request.iteration};"
        return CodeProposal(
            "baseline",
            files,
            "change",
            {},
        )


@pytest.mark.parametrize("bundle_scope", [False, True])
@pytest.mark.parametrize("solution_start", ["original", "best"])
def test_ten_by_ten_through_real_controller_and_codex_factory(
    tmp_path, monkeypatch, bundle_scope, solution_start
):
    config = configuration(tmp_path)
    config["solution_start"] = solution_start
    if bundle_scope:
        full_bundle(config)
    proposer = Proposer()
    bindings, calls = [], []

    def factory(**kwargs):
        bindings.append(kwargs)
        return proposer

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        cfg = executor.envelope.configuration
        assert cfg["scorer_name"] == "evox_problems"
        previous = cfg["benchmark_config"].get("hebe_continuation")
        position = len(calls) % 10
        if solution_start == "best" and len(calls) >= 10:
            assert previous["source"] == "score = 10"
            assert set(previous) == {"task_id", "source", "score", "correct"}
        elif position == 0:
            assert previous is None
        else:
            assert previous["source"] == f"score = {1 if position <= 2 else position}"
            assert set(previous) == {"task_id", "source", "score", "correct"}
        calls.append((candidate_id, previous))
        # Deliberately make round two worse; it must not replace the incumbent.
        score = 0 if position == 1 else position + 1
        row = {
            "task_id": "evox_fixture",
            "sample_index": 0,
            "problem": "Public problem",
            "predicted": f"score = {score}",
            "score": score,
            "correct": True,
            "trajectory": [],
            "ground_truth": "PRIVATE_SENTINEL",
            "rationale": "PRIVATE_SENTINEL",
            "score_metadata": {"metrics": {"combined_score": score}, "private": "PRIVATE_SENTINEL"},
        }
        return ExecutionEvidence(
            candidate_id,
            "complete",
            score=score,
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            rewards=(score,),
            cost=ExecutionCost(prompt_tokens=2, completion_tokens=3),
        ), {"records": [row], "runtime": executor.runtime}

    monkeypatch.setattr("alphahebe.integrations.providers.codex.CodexProposer", factory)
    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    result = run(config, tmp_path / "run")
    assert len(calls) == 100 and len(proposer.requests) == 9

    assert len(bindings) == 1 and bindings[0]["max_model_calls"] == 20
    assert bindings[0]["output_tokens"] == 32768
    assert result["trial_count"] == 10
    assert result["math_evolution"]["solves"] == 100
    assert result["math_evolution"]["solve_limit"] == 100
    assert (tmp_path / "run/selected-answer.txt").read_text() == "score = 10"
    assert not list((tmp_path / "run/private").glob("promotion*"))
    # Completed journals resume without repeating a single solve or proposal.
    assert run(config, tmp_path / "run", resume=True) == result
    assert len(calls) == 100 and len(proposer.requests) == 9

    result_path = next((tmp_path / "run/private/search").glob("*/result.json"))
    forged = json.loads(result_path.read_text())
    forged["math_rounds"][0]["score"] = 999999
    result_path.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="recorded derivation"):
        run(config, tmp_path / "run", resume=True)


def test_all_invalid_math_blocks_remain_unscored(tmp_path, monkeypatch):
    config = configuration(tmp_path, rounds=2)
    config["max_trials"] = 2
    config["optimizer"]["iterations"] = 1
    calls = []

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        calls.append(candidate_id)
        row = {
            "task_id": "evox_fixture",
            "sample_index": 0,
            "problem": "Q",
            "predicted": "",
            "correct": False,
            "score": -1000000000,
            "trajectory": [],
        }
        return ExecutionEvidence(
            candidate_id,
            "complete",
            score=-1000000000,
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            rewards=(-1000000000,),
            cost=ExecutionCost(),
        ), {"records": [row]}

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    result = run(config, tmp_path / "run", proposer=Proposer())
    assert len(calls) == 4
    assert result["best_public_version"] is None
    assert result["selected_execution_status"] == "unscored"
    assert result["math_evolution"]["selected_answer_sha256"] is None
    assert not (tmp_path / "run/selected-answer.txt").exists()


def test_solver_infrastructure_failure_stops_without_budget_refill(tmp_path, monkeypatch):
    config = configuration(tmp_path, rounds=3)
    calls = []

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        calls.append(candidate_id)
        return ExecutionEvidence(
            candidate_id, "failed", error="fixture infrastructure failure"
        ), None

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    with pytest.raises(RuntimeError, match="Math solve 1 failed"):
        run(config, tmp_path / "run", proposer=Proposer())
    assert len(calls) == 1
    assert len(list((tmp_path / "run/private/search").rglob("rounds.json"))) == 1


def test_ale_public_protocol_accepts_codex_without_constructing_model(tmp_path):
    config = configuration(tmp_path)
    config.pop("solution_rounds")
    cfg = config["search"]["configuration"]
    cfg.update(
        benchmark_name="ale_bench",
        scorer_name="ale_bench",
        benchmark_config={
            "problem_ids": ["ahc008"],
            "lite_version": False,
            "code_language": "cpp20",
            "judge_version": "202301",
        },
        scorer_config={"evaluation_mode": "private"},
        ale_feedback={"rounds": 3, "parallel_judges": 8},
    )
    envelope, math, revision, cases = validate_public_search(config)
    assert not math and revision and cases == 50
    assert envelope.configuration["ale_feedback"]["rounds"] == 3
    assert not (tmp_path / "run").exists()
    config["optimizer"]["proposer"]["kind"] = "structured_chat"
    with pytest.raises(ValueError, match="Pi or Codex"):
        validate_public_search(config)


@pytest.mark.parametrize("bundle_scope", [False, True])
def test_ale_codex_loop_selects_only_public_results(tmp_path, monkeypatch, bundle_scope):
    from alphahebe.integrations.diana.benchmarks.ale_bench import revision_record
    from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor

    config = configuration(tmp_path)
    if bundle_scope:
        full_bundle(config)
    config.pop("solution_rounds")
    cfg = config["search"]["configuration"]
    cfg.update(
        benchmark_name="ale_bench",
        scorer_name="ale_bench",
        benchmark_config={
            "problem_ids": ["ahc008"],
            "lite_version": False,
            "code_language": "cpp20",
            "judge_version": "202301",
        },
        scorer_config={"evaluation_mode": "private"},
        ale_feedback={"rounds": 3, "parallel_judges": 8},
    )
    proposer, blocks = Proposer(), []
    monkeypatch.setattr(
        "alphahebe.integrations.providers.codex.CodexProposer", lambda **kw: proposer
    )
    monkeypatch.setattr(HarnessSourceDianaExecutor, "candidate_effect", lambda *args: None)

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        blocks.append(candidate_id)
        sha = hashlib.sha256(payload.content).hexdigest()
        # The second block wins publicly; private aggregates deliberately favor
        # every other block and must never enter the proposer/selection input.
        scores = [1, 10 if len(blocks) == 2 else 2, 0]
        events = []
        for number, score in enumerate(scores, 1):
            events.append(
                {
                    "round": number,
                    "finish_reason": "stop",
                    "source_sha256": sha,
                    "public": {
                        "evaluation_mode": "public",
                        "public_seed_count": 50,
                        "reported_case_count": 50,
                        "absolute_score": score,
                        "score_type": "maximize",
                        "source_sha256": sha,
                        "judge_result": "ACCEPTED",
                        "allow_score_non_ac": False,
                        "case_results": [{"verdict": "ACCEPTED"}] * 50,
                    },
                }
            )
        native = {
            "task_id": "ale_bench_ahc008",
            "sample_index": 0,
            "metadata": {
                "ale_feedback": {"rounds": events, "outcome": "selected", "selected_round": 2}
            },
            "task_metadata": {"score_type": "maximize"},
            "score_metadata": {
                "evaluation_mode": "private",
                "source_sha256": sha,
                "absolute_score": -999 if len(blocks) == 2 else 999,
                "judge_result": "ACCEPTED",
                "private_case_count": 100,
                "rank": 1,
                "performance": 1,
                "private": "PRIVATE_SENTINEL",
            },
        }
        row = revision_record(native, 3)
        ident = uuid4().hex
        folder = executor.root / ident
        write_json(folder / "result.json", {"runtime": executor.runtime, "records": [row]})
        (folder / "traces").mkdir()
        (folder / "traces" / (ident + ".jsonl")).write_text(json.dumps(native) + "\n")
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=sha,
            evaluator_digest=executor.evaluator_digest,
            execution_digest=sha,
            score=row["score"],
            rewards=(row["score"],),
            trajectory_refs=(f"diana://{ident}",),
            cost=ExecutionCost(),
        )

    monkeypatch.setattr(HarnessSourceDianaExecutor, "_execute_material", execute)
    result = run(config, tmp_path / "run")
    assert len(blocks) == 10 and len(proposer.requests) == 9
    assert result["trial_count"] == 10 and result["public_seed_count"] == 50
    assert (
        json.loads((tmp_path / "run/private/search-result.json").read_text())["search_record"][
            "best"
        ]
        == "iteration-000001"
    )
    assert "PRIVATE_SENTINEL" not in str(proposer.requests)
    assert (tmp_path / "run/private/private-aggregates.json").is_file()


def test_ale_bound_continuation_replays_saved_work(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.benchmarks.ale_bench import revision_record
    from alphahebe.integrations.diana.harnesses.harness_source import HarnessSourceDianaExecutor

    config = configuration(tmp_path)
    config.pop("solution_rounds")
    cfg = config["search"]["configuration"]
    cfg.update(
        benchmark_name="ale_bench",
        scorer_name="ale_bench",
        benchmark_config={
            "problem_ids": ["ahc008"],
            "lite_version": False,
            "code_language": "cpp20",
            "judge_version": "202301",
        },
        scorer_config={"evaluation_mode": "private"},
        ale_feedback={"rounds": 3, "parallel_judges": 8},
    )
    proposer, blocks = Proposer(), []
    monkeypatch.setattr(
        "alphahebe.integrations.providers.codex.CodexProposer", lambda **kw: proposer
    )

    def interrupted(*args):
        raise RuntimeError("mock preflight interrupted")

    monkeypatch.setattr(HarnessSourceDianaExecutor, "candidate_effect", interrupted)

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        blocks.append(candidate_id)
        sha = hashlib.sha256(payload.content).hexdigest()
        # The second block wins publicly; private aggregates deliberately favor
        # every other block and must never enter the proposer/selection input.
        scores = [1, 10 if len(blocks) == 2 else 2, 0]
        events = []
        for number, score in enumerate(scores, 1):
            events.append(
                {
                    "round": number,
                    "finish_reason": "stop",
                    "source_sha256": sha,
                    "public": {
                        "evaluation_mode": "public",
                        "public_seed_count": 50,
                        "reported_case_count": 50,
                        "absolute_score": score,
                        "score_type": "maximize",
                        "source_sha256": sha,
                        "judge_result": "ACCEPTED",
                        "allow_score_non_ac": False,
                        "case_results": [{"verdict": "ACCEPTED"}] * 50,
                    },
                }
            )
        native = {
            "task_id": "ale_bench_ahc008",
            "sample_index": 0,
            "metadata": {
                "ale_feedback": {"rounds": events, "outcome": "selected", "selected_round": 2}
            },
            "task_metadata": {"score_type": "maximize"},
            "score_metadata": {
                "evaluation_mode": "private",
                "source_sha256": sha,
                "absolute_score": -999 if len(blocks) == 2 else 999,
                "judge_result": "ACCEPTED",
                "private_case_count": 100,
                "rank": 1,
                "performance": 1,
                "private": "PRIVATE_SENTINEL",
            },
        }
        row = revision_record(native, 3)
        ident = uuid4().hex
        folder = executor.root / ident
        write_json(folder / "result.json", {"runtime": executor.runtime, "records": [row]})
        (folder / "traces").mkdir()
        (folder / "traces" / (ident + ".jsonl")).write_text(json.dumps(native) + "\n")
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=sha,
            evaluator_digest=executor.evaluator_digest,
            execution_digest=sha,
            score=row["score"],
            rewards=(row["score"],),
            trajectory_refs=(f"diana://{ident}",),
            cost=ExecutionCost(),
        )

    monkeypatch.setattr(HarnessSourceDianaExecutor, "_execute_material", execute)
    with pytest.raises(RuntimeError, match="mock preflight interrupted"):
        run(config, tmp_path / "run")
    assert len(blocks) == 1 and len(proposer.requests) == 1
    journal = json.loads((tmp_path / "run/private/method-calls.json").read_text())
    old = journal["state"]["identity"]
    from copy import deepcopy

    from alphahebe._internal.json_file import digest
    from alphahebe.integrations.diana.runtime import execution

    implementation = deepcopy(old["search"]["implementation"])
    implementation["code_digest"] = "b" * 64
    new = deepcopy(old)
    new["search"]["implementation"] = implementation
    binding = {
        "schema": "alphahebe.diana.code-transition.v1",
        "old_identity_digest": digest(old),
        "new_identity_digest": digest(new),
    }
    monkeypatch.setattr(execution, "implementation_identity", lambda: implementation)
    monkeypatch.setattr(HarnessSourceDianaExecutor, "candidate_effect", lambda *args: None)
    result = run(config, tmp_path / "run", resume=True, recovery_binding=binding)
    assert len(blocks) == 10 and len(proposer.requests) == 9
    assert result["trial_count"] == 10
    assert (
        json.loads((tmp_path / "run/private/code-transition-v1.json").read_text())["binding"]
        == binding
    )
    resumed = json.loads((tmp_path / "run/private/method-calls.json").read_text())
    assert resumed["state"]["identity"] == old
    assert all(call["status"] == "complete" for call in resumed["state"]["calls"])


def test_math_projection_uses_original_public_boundary(monkeypatch):
    from alphadiana.benchmarks.base import BenchmarkTask
    from alphadiana.benchmarks.skydiscover.problems import EvoXProblemsBenchmark

    task = BenchmarkTask("one", "public seed", ground_truth="PRIVATE_SENTINEL")
    monkeypatch.setattr(
        EvoXProblemsBenchmark, "public_task", lambda self, t: replace(t, ground_truth=None)
    )
    benchmark = MathRoundBenchmark()
    benchmark.continuation = {"task_id": "one", "source": "score = 2", "score": 2, "correct": True}
    public = benchmark.public_task(task)
    assert public.ground_truth is None and "PRIVATE_SENTINEL" not in str(public)
    assert "score = 2" in public.problem
    benchmark.continuation["task_id"] = "other"
    with pytest.raises(ValueError, match="bound task"):
        benchmark.public_task(task)


def test_real_diana_workers_receive_sequential_public_solutions(tmp_path, model_endpoint):
    from tests.integration.diana.runtime.test_execution import (
        _evox_checkout,
        _evox_envelope,
        material,
    )

    endpoint, requests = model_endpoint
    root, revision = _evox_checkout(tmp_path)
    materializer = SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("candidate.ts", "replace_file")}))
    )
    executor = MathEvolutionExecutor(
        tmp_path / "private",
        _evox_envelope(root, revision),
        materializer=materializer,
        agent={
            "name": "pi",
            "version": "fixture",
            "config": {"image": "sha256:" + "a" * 64, "model": "fixture", "api_base": endpoint},
        },
        entrypoint="candidate.ts",
        rounds=3,
    )
    agent = material(endpoint, "program-v2")
    result = executor._execute_material(
        DianaAgentConfigCodec().dump(agent), agent, candidate_id="fixture"
    )
    assert result.status == "complete" and result.score == 2
    assert len(requests) == 3
    assert "Best valid solution so far" not in str(requests[0])
    assert all("Best valid solution so far" in str(r) for r in requests[1:])
    assert all("never-send-to-agent" not in str(r) for r in requests)


pytest_plugins = ("tests.integration.diana.runtime.test_execution",)


@pytest.mark.parametrize("later", [False, True])
@pytest.mark.parametrize("automatic", [False, True])
def test_math_recovery_accounts_failed_slot_and_reuses_linked_history(
    tmp_path, monkeypatch, later, automatic
):
    from contextlib import contextmanager
    from copy import deepcopy

    from alphahebe._internal.json_file import digest
    from alphahebe.integrations.diana.runtime import execution
    from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
    from alphahebe.runs import RunRepository

    config = configuration(tmp_path, rounds=5)
    config["max_trials"] = 2
    config["optimizer"]["iterations"] = 1
    out = tmp_path / "run"
    proposer = Proposer()
    calls = []
    interrupted = [True]

    @contextmanager
    def staged(self, tree):
        yield {}

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        calls.append(candidate_id)
        artifact = hashlib.sha256(payload.content).hexdigest()
        if (
            candidate_id.endswith("-solve-3")
            and ("baseline-solve" not in candidate_id) == later
            and interrupted[0]
        ):
            interrupted[0] = False
            return ExecutionEvidence(
                candidate_id, "failed", artifact_digest=artifact, error="failed"
            ), None
        index = int(candidate_id.rsplit("-", 1)[-1])
        row = {
            "task_id": "evox_fixture",
            "sample_index": 0,
            "problem": "fixture",
            "predicted": f"score = {index}",
            "score": index,
            "correct": True,
            "trajectory": [],
        }
        execution_id = uuid4().hex
        evaluator = "c" * 64
        result = {"records": [row]}
        write_json(executor.root / execution_id / "result.json", result)
        execution_digest = hashlib.sha256(
            canonical_bytes(
                {"artifact": artifact, "evaluator": evaluator, "execution_id": execution_id}
            )
        ).hexdigest()
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=artifact,
            evaluator_digest=evaluator,
            execution_digest=execution_digest,
            score=index,
            rewards=(index,),
            trajectory_refs=(f"diana://{execution_id}",),
        ), result

    monkeypatch.setattr(MathEvolutionExecutor, "_staged_candidate", staged)
    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    with pytest.raises(RuntimeError, match="Math solve 3 failed"):
        run(config, out, proposer=proposer)
    assert len(calls) == (8 if later else 3)
    assert len(proposer.requests) == (1 if later else 0)
    private = out / "private"
    old = json.loads((private / "search-calls.json").read_text())["state"]["identity"]
    implementation = deepcopy(old["search"]["implementation"])
    implementation["code_digest"] = "b" * 64
    new = deepcopy(old)
    new["search"]["implementation"] = implementation
    monkeypatch.setattr(execution, "implementation_identity", lambda: implementation)
    block = next(
        p.parent
        for p in (private / "search").glob("*/rounds.json")
        if json.loads(p.read_text())[-1]["evidence"]["status"] == "failed"
    )
    receipts = json.loads((block / "rounds.json").read_text())
    hashes = {}
    for item in receipts[:-1]:
        ref = next(x[8:] for x in item["evidence"]["trajectory_refs"] if x.startswith("diana://"))
        path = block / f"round-{item['round']:03d}" / ref / "result.json"
        hashes[str(item["round"])] = hashlib.sha256(path.read_bytes()).hexdigest()
    partial = {
        "schema": "alphahebe.math-block-continuation.v1",
        "rounds_digest": digest(receipts),
        "result_digests": hashes,
        "consumed": 3,
    }
    repo = RunRepository(
        out / "history", protected_access_token=(private / "history-access").read_text()
    )
    original = next(e for e in repo.list_executions("meta_harness") if e.status == "failed")
    wrapper = tmp_path / "podman"
    wrapper.write_text("fixture")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + ":" + __import__("os").environ["PATH"])
    resource = {
        "schema": "alphahebe.math-podman-safety.v1",
        "old_pids_limit": None,
        "old_limit_evidence": "historical limit unknown; peer containers 2048",
        "new_pids_limit": 1024,
        "init": True,
        "wrapper_sha256": hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        "comparability": "fixture resource delta",
    }
    binding = {
        "schema": "alphahebe.math-recovery.v2" if later else "alphahebe.math-recovery.v1",
        "original_execution_id": original.execution_id,
        "block_id": block.name,
        "partial": partial,
        "resource": resource,
        "transition": {
            "schema": "alphahebe.diana.code-transition.v1",
            "old_identity_digest": digest(old),
            "new_identity_digest": digest(new),
        },
    }
    recovery = {"recover": True} if automatic else {"recovery_binding": binding}
    result = run(config, out, resume=True, proposer=proposer, **recovery)
    assert len(calls) == 10 and len(proposer.requests) == 1
    assert [int(x.rsplit("-", 1)[-1]) for x in calls[:5]] == [1, 2, 3, 4, 5]
    assert result["math_evolution"]["solves"] == 10
    assert result["math_evolution"]["curve"][7 if later else 2]["status"] == "failed"
    assert repo.get_execution(original.execution_id).status == "failed"
    linked = [
        e
        for e in repo.list_executions("meta_harness")
        if e.replay_of_execution_id == original.execution_id
    ]
    assert len(linked) == 1 and linked[0].status == "complete"
    assert run(config, out, resume=True, proposer=proposer, **recovery) == result
    assert len(calls) == 10 and len(proposer.requests) == 1


@pytest.mark.parametrize("solution_start", ["original", "best"])
@pytest.mark.parametrize("workflow", [False, True])
def test_configuration_math_blocks_inherit_only_verified_search_best(
    tmp_path, monkeypatch, solution_start, workflow
):
    from alphahebe.integrations.diana.optimization.math_evolution import (
        MathConfigurationEvolutionExecutor,
    )
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    config = configuration(tmp_path, rounds=3)
    envelope = EvaluationEnvelope(**config["search"])
    agent = config["artifact"]["agent"]
    executor_type = MathConfigurationEvolutionExecutor
    executor_options = {}
    if workflow:
        from alphahebe.integrations.diana.harnesses.pi_workflow import (
            INITIAL_PI_WORKFLOW,
            PI_WORKFLOW_KEY,
            PiWorkflowCodec,
        )
        from alphahebe.integrations.diana.optimization.math_evolution import (
            MathWorkflowEvolutionExecutor,
        )

        agent["config"].update(max_turns=18, **{PI_WORKFLOW_KEY: INITIAL_PI_WORKFLOW})
        executor_type = MathWorkflowEvolutionExecutor
        executor_options["agent"] = agent
        payload = PiWorkflowCodec().dump(agent)
    else:
        payload = DianaAgentConfigCodec().dump(agent)
    supplied = []
    outcomes = iter(
        [
            (5, True),
            (99, False),
            (4, True),
            (1, True),
            (6, True),
            (2, True),
            (0, False),
            (0, False),
            (0, False),
        ]
    )

    def execute(executor, payload, material, *, candidate_id, timeout_s=None):
        supplied.append(
            executor.envelope.configuration["benchmark_config"].get("hebe_continuation")
        )
        score, valid = next(outcomes)
        row = {
            "task_id": "evox_fixture",
            "sample_index": 0,
            "problem": "Q",
            "predicted": f"score = {score}",
            "score": score,
            "correct": valid,
            "trajectory": [],
        }
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            score=score,
            cost=ExecutionCost(),
        ), {"records": [row]}

    monkeypatch.setattr(DianaExecutor, "_run_material", execute)
    root = tmp_path / "measurements"
    executor = executor_type(
        root, envelope, rounds=3, solution_start=solution_start, **executor_options
    )
    first = executor.execute(payload, candidate_id="first")
    assert first.score == 5 and first.successes == (True,)
    # A fresh executor must restore the same state from disk.
    executor = executor_type(
        root, envelope, rounds=3, solution_start=solution_start, **executor_options
    )
    second = executor.execute(payload, candidate_id="second")
    assert second.score == 6
    third = executor.execute(payload, candidate_id="invalid")
    assert third.successes == (False,)
    sources = [x["source"] if x else None for x in supplied]
    assert sources[:3] == [None, "score = 5", "score = 5"]
    assert sources[3:6] == (
        ["score = 5", "score = 5", "score = 6"]
        if solution_start == "best"
        else [None, "score = 1", "score = 6"]
    )
    assert sources[6:] == (["score = 6"] * 3 if solution_start == "best" else [None] * 3)
    if solution_start == "best":
        assert executor._prior_solution()["score"] == 6
        state = json.loads((root / "best-solution.json").read_text())
        result_path = root / state["block"] / "result.json"
        forged = json.loads(result_path.read_text())
        forged["math_rounds"][0]["score"] = 9999
        result_path.write_text(json.dumps(forged))
        with pytest.raises(ValueError, match="recorded result"):
            executor.execute(payload, candidate_id="tampered")
        assert len(supplied) == 9
        (root / "best-solution.json").unlink()
        with pytest.raises(ValueError, match="state is missing"):
            executor.execute(payload, candidate_id="missing-state")
        assert len(supplied) == 9

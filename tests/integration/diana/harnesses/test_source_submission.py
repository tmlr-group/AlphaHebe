"""Real Diana transport checks; no optimizer or program score is simulated."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask

from alphahebe.integrations.bindings.source import (
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)
from alphahebe.integrations.diana.benchmarks.evox import EvoXTrainingFeedback
from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter
from alphahebe.integrations.diana.harnesses.source_submission import (
    SourceSubmissionAgent,
    SourceSubmissionDianaExecutor,
)
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    EvaluationEnvelope,
)
from alphahebe.integrations.diana.runtime.replay import main as replay_main
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.runs import RunRepository

SOURCE = "def run_packing():\n    return [], [], 0\n"


def materializer():
    return SourceWorkspaceMaterializer(
        "a" * 40, SourceMutationPolicy(frozenset({SourceSelector("solver.py", "replace_file")}))
    )


def test_submission_keeps_full_source_and_enforces_public_task():
    agent = SourceSubmissionAgent()
    config = {"source": SOURCE, "source_sha256": hashlib.sha256(SOURCE.encode()).hexdigest()}
    agent.setup(config)
    response = agent.solve(BenchmarkTask("one", "submit a program", None))
    assert response.answer == SOURCE
    assert SOURCE in response.raw_output
    with pytest.raises(ValueError, match="public task"):
        agent.solve(BenchmarkTask("one", "submit a program", "private"))
    with pytest.raises(ValueError, match="digest"):
        agent.setup({**config, "source_sha256": "0" * 64})
    with pytest.raises(ValueError, match="parser would alter"):
        agent.setup({"source": "# ```", "source_sha256": "unused"})


def test_source_submission_reaches_real_diana_scorer(tmp_path, capsys):
    # Exact-match verifies transport only, not Circle Packing quality. The
    # official benchmark run is a separate live integration acceptance check.
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": "one", "problem": "Submit source", "answer": SOURCE}]
            },
            "task_retries": 0,
        }
    )
    adapter = materializer()
    executor = SourceSubmissionDianaExecutor(
        tmp_path / "evidence",
        envelope,
        materializer=adapter,
        source_file="solver.py",
        trusted_source=True,
    )
    tree = SourceTree("a" * 40, {"solver.py": SOURCE.encode()})
    payload = adapter.dump(tree)
    repository = RunRepository(tmp_path / "history")
    repository.create_run("transport", {"purpose": "constructed transport contract"})
    artifacts = SourceArtifactAdapter(
        repository, "transport", revision=tree.revision, policy=adapter.policy
    )
    baseline = artifacts.seed(tree)
    collector = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, executor),
        repository,
        run_id="transport",
        authority="search",
        envelope=executor.identity,
    )
    result = collector.collect(baseline, "baseline")
    assert result.status == "complete", result.error
    assert result.score == 1.0
    assert result.artifact_digest == hashlib.sha256(payload.content).hexdigest()
    ref = next(ref for ref in result.trajectory_refs if ref.startswith("diana://"))
    record = json.loads((executor.root / ref[8:] / "result.json").read_text())["records"][0]
    assert record["predicted"] == SOURCE
    assert not list(executor.root.rglob("request.json"))
    wrong = adapter.dump(SourceTree("a" * 40, {"solver.py": b"print('different')\n"}))
    changed = executor.execute(wrong, candidate_id="changed")
    assert changed.status == "complete"
    assert changed.score == 0.0
    assert changed.artifact_digest != result.artifact_digest
    envelope_path = tmp_path / "evaluation.json"
    envelope_path.write_text(json.dumps(asdict(envelope)))
    execution_id = collector.execution_id_for("baseline")
    assert (
        replay_main(
            [
                str(repository.root),
                execution_id,
                str(envelope_path),
                "--output",
                str(tmp_path / "replayed"),
                "--key",
                "transport-replay",
                "--trust-source",
            ]
        )
        == 0
    )
    replay = json.loads(capsys.readouterr().out)
    assert replay["status"] == "complete"
    assert replay["replay_of_execution_id"] == execution_id
    assert replay["artifact_version_id"] == baseline.version_id


def test_source_submission_requires_trust(tmp_path):
    envelope = EvaluationEnvelope({"benchmark_name": "unused", "scorer_name": "unused"})
    with pytest.raises(PermissionError, match="explicit trust"):
        SourceSubmissionDianaExecutor(
            tmp_path,
            envelope,
            materializer=materializer(),
            source_file="solver.py",
            trusted_source=False,
        )


def test_official_ale_submission_uses_scorer_owned_docker_without_host_trust(tmp_path):
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "ale_bench",
            "scorer_name": "ale_bench",
            "scorer_config": {"evaluation_mode": "public"},
            "max_concurrent": 1,
        },
        imports=("alphadiana.benchmarks.ale_bench",),
    )
    executor = SourceSubmissionDianaExecutor(
        tmp_path,
        envelope,
        materializer=materializer(),
        source_file="solver.py",
        trusted_source=False,
    )
    assert executor.identity["execution_isolation"] == "official-ale-docker"
    assert executor.identity["container_cleanup"] is None


def test_ale_named_scorer_without_matching_benchmark_requires_trust(tmp_path):
    envelope = EvaluationEnvelope({"benchmark_name": "unused", "scorer_name": "ale_bench"})
    with pytest.raises(PermissionError, match="explicit trust"):
        SourceSubmissionDianaExecutor(
            tmp_path,
            envelope,
            materializer=materializer(),
            source_file="solver.py",
            trusted_source=False,
        )


def test_example_rejects_git_output_before_loading_benchmark_or_spending(
    tmp_path, pi_circle_example
):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q", str(workspace)], check=True)
    with pytest.raises(ValueError, match="outside active Git worktree"):
        pi_circle_example.run(
            SimpleNamespace(
                trust_generated_code=True,
                iterations=1,
                evaluation_timeout=10,
                output=workspace / "runs" / "experiment",
            )
        )
    assert not (workspace / "runs").exists()


def test_source_submission_excludes_credentials(tmp_path):
    credentials = EvaluationEnvelope(
        {"benchmark_name": "unused", "scorer_name": "unused"},
        credential_env={"api_key": "TEST_API_KEY"},
    )
    with pytest.raises(ValueError, match="credentials"):
        SourceSubmissionDianaExecutor(
            tmp_path,
            credentials,
            materializer=materializer(),
            source_file="solver.py",
            trusted_source=True,
        )


@pytest.mark.parametrize("concurrency", [0, 2, None, True])
def test_container_parallelism_rejected_before_worker_or_output(tmp_path, monkeypatch, concurrency):
    from alphahebe.integrations.diana.harnesses import source_submission

    monkeypatch.setattr(
        source_submission.DianaExecutor,
        "__init__",
        lambda *a, **k: pytest.fail("Invalid concurrency must fail before executor setup"),
    )
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "evox_problems",
            "scorer_name": "circle_packing_container",
            "max_concurrent": concurrency,
            "num_samples": 2,
        }
    )
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match="requires max_concurrent=1"):
        SourceSubmissionDianaExecutor(
            output,
            envelope,
            materializer=materializer(),
            source_file="solver.py",
            trusted_source=False,
        )
    assert not output.exists()


def test_outer_worker_interruption_still_cleans_owned_containers(tmp_path, monkeypatch):
    from alphahebe.integrations.diana.harnesses import source_submission

    cleaned = []
    monkeypatch.setattr(
        source_submission,
        "DockerPythonRunner",
        lambda config: SimpleNamespace(cleanup_owner=cleaned.append),
    )
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "evox_problems",
            "scorer_name": "circle_packing_container",
            "scorer_config": {"container": {"image": "sha256:" + "a" * 64}},
        }
    )
    adapter = materializer()
    executor = SourceSubmissionDianaExecutor(
        tmp_path, envelope, materializer=adapter, source_file="solver.py", trusted_source=False
    )

    def interrupted(payload, material, **kwargs):
        assert material["config"]["container_owner"].startswith("hebe-eval-")
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "_execute_material", interrupted)
    with pytest.raises(KeyboardInterrupt):
        executor.execute(
            adapter.dump(SourceTree("a" * 40, {"solver.py": SOURCE.encode()})), candidate_id="C0"
        )
    assert len(cleaned) == 1
    assert cleaned[0].startswith("hebe-eval-")


def test_training_metrics_projection_never_accepts_promotion():
    with pytest.raises(ValueError, match="Only search"):
        EvoXTrainingFeedback(SimpleNamespace(authority="promotion"), object())


@pytest.mark.parametrize("with_geometry", [False, True])
def test_training_metrics_projection_excludes_evaluator_internals(tmp_path, with_geometry):
    run_id = "a" * 32
    result_dir = tmp_path / run_id
    result_dir.mkdir()
    result = {
        "runtime": {"revision": "pinned"},
        "records": [
            {
                "task_id": "packing",
                "sample_index": 0,
                "problem": "Maximize radii",
                "predicted": SOURCE,
                "trajectory": [{"role": "assistant", "content": SOURCE}],
                "score": 0.5,
                "correct": True,
                "ground_truth": "protected evaluator",
                "rationale": "private scorer rationale",
                "score_metadata": {
                    "metrics": {"sum_radii": 1.3175, "not_authorized": 42},
                    "candidate_error": "Invalid shapes: expected 26 radii",
                    "private": "scorer internal data",
                },
            }
        ],
    }
    geometry = {"centers": [[0.5, 0.5]] * 26, "radii": [0.0] * 26}
    if with_geometry:
        result["records"][0]["score_metadata"]["packing_geometry"] = geometry
    (result_dir / "result.json").write_text(json.dumps(result))
    evidence = SimpleNamespace(
        artifact_digest="source-digest",
        score=0.5,
        rewards=(0.5,),
        trajectory_refs=(f"diana://{run_id}",),
    )
    collector = SimpleNamespace(authority="search", evidence={"C0": evidence})
    executor = SimpleNamespace(
        root=tmp_path,
        runtime=result["runtime"],
        envelope=SimpleNamespace(
            configuration={
                "scorer_name": "circle_packing_container" if with_geometry else "evox_problems"
            }
        ),
    )
    feedback = SimpleNamespace(candidate_id="C0", artifact_digest="source-digest", score=0.5)
    projection = EvoXTrainingFeedback(collector, executor, metric_keys=("sum_radii",))
    projected = projection(feedback)
    assert projection.identity["scorer_metric_keys"] == ["sum_radii"]
    assert projected["per_task"] == {"packing": 0.5}
    assert projected["examples"][0]["metrics"] == {"sum_radii": 1.3175}
    assert projected["examples"][0]["output"] == SOURCE
    assert projected["examples"][0]["candidate_error"] == "Invalid shapes: expected 26 radii"
    assert projection.identity["candidate_error"] == "authorized_training_verdict"
    assert projected["examples"][0]["evidence_id"] in projected["evidence_ids"]
    assert "private" not in json.dumps(projected)
    assert "protected evaluator" not in json.dumps(projected)
    assert projection.identity["schema"] == "alphahebe.evox-training-feedback.v3"
    assert projected["examples"][0]["packing_geometry"] == (geometry if with_geometry else None)
    if with_geometry:
        # A candidate-declared score cannot enter the geometry-only projection.
        geometry["reported_sum"] = 9999999
        (result_dir / "result.json").write_text(json.dumps(result))
        with pytest.raises(ValueError, match="only declared numeric arrays"):
            projection(feedback)

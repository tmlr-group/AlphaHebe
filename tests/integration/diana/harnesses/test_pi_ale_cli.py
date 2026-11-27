"""Public ALE composition checks before a live official Docker run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.bindings.source import SourceMutationPolicy, SourceSelector
from alphahebe.integrations.bindings.source_search import SourceFileAdapter


@pytest.fixture
def ale_example():
    path = Path(__file__).resolve().parents[4] / "examples/integrations/pi_ale_bench.py"
    spec = importlib.util.spec_from_file_location("pi_ale_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ale_envelopes_separate_public_search_from_private_promotion(ale_example):
    search = ale_example._envelope("ahc027", "cpp20", "public", 7200)
    promotion = ale_example._envelope("ahc027", "cpp20", "private", 7200)
    assert search.configuration["benchmark_config"] == promotion.configuration["benchmark_config"]
    assert search.configuration["scorer_config"]["evaluation_mode"] == "public"
    assert promotion.configuration["scorer_config"]["evaluation_mode"] == "private"
    assert (
        search.public_identity()["evaluation_digest"]
        != promotion.public_identity()["evaluation_digest"]
    )


def test_ale_seed_is_pinned_and_source_mutation_is_real(tmp_path, ale_example):
    workspace, revision = ale_example._seed_workspace(
        tmp_path, "int main() { return 0; }\n", "candidate.cpp"
    )
    assert ale_example._git(workspace, "status", "--porcelain") == ""
    policy = SourceMutationPolicy(frozenset({SourceSelector("candidate.cpp", "replace_file")}))
    materializer = ale_example.SourceWorkspaceMaterializer(revision, policy)
    baseline = materializer.load(workspace)
    port = SourceFileAdapter(materializer)
    changed = port.rebuild(baseline, {"candidate.cpp": "int main() { return 1; }\n"})
    assert changed.files["candidate.cpp"] != baseline.files["candidate.cpp"]
    assert port.candidate_digest(changed) != port.candidate_digest(baseline)
    assert ale_example._git(workspace, "status", "--porcelain") == ""


def test_ale_run_does_not_publish_method_failure_as_success(tmp_path, ale_example, monkeypatch):
    monkeypatch.setattr(
        ale_example.ALEBenchBenchmark,
        "load_tasks",
        lambda _self, _config: [
            SimpleNamespace(task_id="public-fixture", attachments={}, problem="Public fixture")
        ],
    )
    monkeypatch.setattr(
        ale_example.WorkflowOptimizationController,
        "run",
        lambda _self, _baseline: SimpleNamespace(
            reason="method_failed", to_record=lambda: {"reason": "method_failed"}
        ),
    )
    seed = tmp_path / "seed.cpp"
    seed.write_text("int main() { return 0; }\n")
    with pytest.raises(RuntimeError, match="method_failed"):
        ale_example.run(
            SimpleNamespace(
                method="auto",
                iterations=1,
                evaluation_timeout=7200,
                agent_timeout=600,
                output=tmp_path / "output",
                seed_source=seed,
                language="cpp20",
                problem_id="public-fixture",
            ),
            session=SimpleNamespace(identity={"backend": "fixture"}),
        )
    assert not (tmp_path / "output" / "summary.json").exists()

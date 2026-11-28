"""Hebe's immutable envelope and canonical Diana provider boundary."""

import hashlib

import pytest

from alphahebe.integrations.diana.runtime.worker import _bind_evox_evaluator


def test_native_benchmark_accepts_deeply_immutable_evaluation_configuration(tmp_path, monkeypatch):
    from alphadiana.benchmarks.skydiscover import catalog as evox_native
    from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark

    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    seed = tmp_path / "seed.py"
    seed.write_text("def solve(): return 7\n")
    evaluator = tmp_path / "evaluator" / "evaluator.py"
    evaluator.parent.mkdir()
    evaluator.write_text("# constructed verifier fixture\n")
    monkeypatch.setattr(evox_native, "_verify_checkout", lambda *args: (tmp_path, "a" * 40))
    task = {
        "id": "fixture",
        "source_repository": str(tmp_path),
        "source_revision": "a" * 40,
        "seed_file": str(seed),
        "seed_sha256": hashlib.sha256(seed.read_bytes()).hexdigest(),
        "evaluator_file": str(evaluator),
        "evaluator_sha256": hashlib.sha256(evaluator.read_bytes()).hexdigest(),
        "evaluator_tree_sha256": evox_native._tree_digest(evaluator.parent),
        "public_prompt": "Solve the constructed fixture.",
        "public_prompt_sha256": hashlib.sha256(b"Solve the constructed fixture.").hexdigest(),
    }
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "evox_native",
            "scorer_name": "evox_native",
            "benchmark_config": {"task": task, "authority": "search"},
        }
    )
    loaded = EvoXNativeBenchmark().load_tasks(envelope.configuration["benchmark_config"])
    assert loaded[0].task_id == "evox_fixture"
    assert "def solve(): return 7" in loaded[0].problem


def test_worker_binds_private_registry_without_mutating_public_identity(tmp_path):
    native = {"benchmark_name": "evox_native", "scorer_name": "evox_native"}
    _bind_evox_evaluator(native, str(tmp_path / "traces"))
    assert native["scorer_config"]["control_root"] == str(tmp_path / "native-processes")


@pytest.mark.parametrize("family", ["benchmark", "scorer"])
def test_worker_rejects_same_key_registered_by_another_provider(tmp_path, monkeypatch, family):
    import importlib

    from alphadiana.workflows.setup.components import BenchmarkRegistry, ScorerRegistry

    importlib.import_module("alphadiana.benchmarks.skydiscover.benchmark")
    importlib.import_module("alphadiana.benchmarks.skydiscover.scorer")
    registry = BenchmarkRegistry if family == "benchmark" else ScorerRegistry
    monkeypatch.setitem(registry._registry, "evox_native", type("ForeignProvider", (), {}))
    with pytest.raises(ValueError, match="verified Diana provider"):
        _bind_evox_evaluator(
            {"benchmark_name": "evox_native", "scorer_name": "evox_native"}, tmp_path / "traces"
        )


def test_worker_refuses_caller_selected_registry(tmp_path):
    with pytest.raises(ValueError, match="private execution supervisor"):
        _bind_evox_evaluator(
            {
                "benchmark_name": "evox_native",
                "scorer_name": "evox_native",
                "scorer_config": {"control_root": str(tmp_path / "foreign")},
            },
            tmp_path / "traces",
        )

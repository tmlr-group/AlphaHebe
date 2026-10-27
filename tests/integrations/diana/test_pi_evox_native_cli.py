"""Native example contracts; these fixtures never contact a model provider."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("psutil")

from alphahebe.integrations.diana import pi_target
from alphahebe.integrations.diana.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.runs import RunRepository


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[3] / "examples" / "pi_evox_native.py"
    spec = importlib.util.spec_from_file_location("hebe_pi_evox_native_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_is_only_mutable_harness_material(example):
    material = pi_target.validate_target_artifact(example.seed_harness())
    assert set(material["config"]) == {"harness"}
    assert len(material["config"]["harness"]["stages"]) == 1


def test_public_execution_contract_excludes_runtime_paths(example):
    # asdict accepts only dataclasses, as the real runner configuration requires.
    from alphahebe.integrations.diana.native_program import NativeProgramConfig

    native = NativeProgramConfig(python=__import__("sys").executable)
    task = {
        "interface": "solve() -> array",
        "dependency_requirements": ["numpy"],
        "helper_files": {"public.py": "/private/not-for-the-model/public.py"},
    }
    context = example.execution_context(
        task, native, {"schema": "synthetic", "software_roots": ["/private/not-for-the-model"]}
    )
    assert "public.py" in context and "numpy" in context
    assert native.python not in context and "/private/not-for-the-model" not in context


@pytest.mark.parametrize("corrupt", ["version", "payload"])
def test_export_resume_rejects_foreign_or_corrupted_selected_bytes(example, tmp_path, corrupt):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("test", {})
    adapter = ConfigurationArtifactAdapter(
        repository,
        "test",
        policy=StructuredMutationPolicy(
            frozenset({ConfigSelector(("config", "harness", "system_prompt"))})
        ),
        method_id="fixture",
    )
    selected = adapter.seed(example.seed_harness())
    path = tmp_path / "selected"
    example.export_selected(repository, selected, path, adapter)
    example.export_selected(repository, selected, path, adapter)
    if corrupt == "version":
        manifest = json.loads((path / "manifest.json").read_text())
        manifest["version"]["version_id"] = "foreign-version"
        (path / "manifest.json").write_text(json.dumps(manifest))
    else:
        (path / "payload.bin").write_bytes(b"foreign-payload")
    with pytest.raises(ValueError, match="Existing export"):
        example.export_selected(repository, selected, path, adapter)


def test_native_binding_validates_runtime_before_target_dispatch(tmp_path, monkeypatch):
    from alphahebe.integrations.diana import native_program
    from alphahebe.integrations.diana.benchmarks import evox_native

    validated = []
    monkeypatch.setattr(
        evox_native, "validate_native_task", lambda task, authority: validated.append(authority)
    )
    monkeypatch.setattr(
        native_program, "NativeProgramConfig", lambda **_: SimpleNamespace(timeout_seconds=5)
    )
    monkeypatch.setattr(
        native_program,
        "NativePythonRunner",
        lambda _: SimpleNamespace(preflight=lambda: {"fixed": True, "roots": ["/runtime"]}),
    )
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "evox_native",
            "benchmark_config": {"task": {}, "authority": "search"},
            "scorer_name": "evox_native",
            "scorer_config": {
                "native": {},
                "runtime_identity": {"fixed": True, "roots": ["/runtime"]},
            },
        },
        timeout_seconds=100,
    )
    target = PiOptimizerConfig(
        provider="fixture", model="fixed-model", api_key_env="SYNTHETIC_KEY", timeout_seconds=10
    )
    executor = pi_target.PiTargetDianaExecutor(
        tmp_path, envelope, target=target, execution_context="fixed native contract"
    )
    assert validated == ["search"]
    assert executor.container is None
    assert executor.identity["native_cleanup"] == (
        "controller-owned-pid-created-plus-worker-process-group"
    )
    changed = dict(envelope.configuration)
    changed["scorer_config"] = {"native": {}, "runtime_identity": {"fixed": False}}
    with pytest.raises(ValueError, match="runtime changed"):
        pi_target.PiTargetDianaExecutor(
            tmp_path / "invalid",
            replace(envelope, configuration=changed),
            target=target,
            execution_context="fixed native contract",
        )

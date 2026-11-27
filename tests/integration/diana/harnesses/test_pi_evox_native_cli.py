"""Native example contracts; these fixtures never contact a model provider."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("psutil")

from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.diana.harnesses import pi_target
from alphahebe.integrations.diana.runtime.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.control import WorkflowOptimizationResult
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs import RunRepository
from alphahebe.runs.search_journal import SearchJournal


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[4] / "examples/integrations/pi_evox_native.py"
    spec = importlib.util.spec_from_file_location("hebe_pi_evox_native_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_seed_is_only_mutable_harness_material(example):
    material = pi_target.validate_target_artifact(example.seed_harness())
    assert set(material["config"]) == {"harness"}
    assert len(material["config"]["harness"]["stages"]) == 1


def test_example_resolves_portable_catalog_before_runtime_setup(example, tmp_path, monkeypatch):
    catalog = tmp_path / "portable" / "catalog.json"
    catalog.parent.mkdir()
    catalog.write_text(json.dumps({"tasks": [{"id": "circle", "seed_file": "../seed.py"}]}))

    class ReachedRuntime(Exception):
        pass

    def inspect_binding(task, base):
        assert base == catalog.parent.resolve()
        assert task["seed_file"] == "../seed.py"
        raise ReachedRuntime

    monkeypatch.setattr(example, "resolve_catalog_task", inspect_binding, raising=False)
    with pytest.raises(ReachedRuntime):
        example.run(SimpleNamespace(catalog=catalog, task="circle"))


def test_public_execution_contract_excludes_runtime_paths(example):
    # asdict accepts only dataclasses, as the real runner configuration requires.
    from alphadiana.harness.native_program import NativeProgramConfig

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
    from alphadiana.benchmarks.evox import catalog as evox_native
    from alphadiana.harness import native_program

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
        lambda _: SimpleNamespace(
            preflight=lambda: {"fixed": True, "roots": ["/runtime"]}, close=lambda: None
        ),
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


def _decision_fixture(**changes):
    baseline = SimpleNamespace(version_id="baseline")
    challenger = SimpleNamespace(version_id="challenger")
    values = {
        "candidate_version": challenger,
        "incumbent_version": baseline,
        "incumbent": ExecutionEvidence(
            "incumbent", "complete", evaluator_digest="resolved-config-plus-dataset", score=0.4
        ),
        "candidate": ExecutionEvidence(
            "candidate",
            "failed",
            evaluator_digest="configured-only",
            error="fixture provider refusal evidence; preserve literally",
        ),
        "selected": "incumbent",
        "selected_version": baseline,
        "promoted": False,
        "reason": "candidate_failed",
    }
    values.update(changes)
    return SimpleNamespace(**values)


def test_rejected_candidate_delivers_complete_baseline_and_explicit_failure(example):
    result = _decision_fixture()
    selected, outcome, summary = example.promotion_delivery(result)
    assert selected == "incumbent"
    assert outcome == "rejected"
    assert summary["completion_status"] == "completed_with_rejected_candidate"
    assert summary["incumbent_promotion_status"] == "complete"
    assert summary["candidate_promotion_status"] == "failed"
    assert summary["candidate_promotion_score"] is None
    assert summary["candidate_promotion_error"] == result.candidate.error


@pytest.mark.parametrize("reason", ["evaluator_mismatch", "invalid_proposal", "method_failed"])
def test_other_rejections_are_not_relabelled_as_completed(example, reason):
    result = _decision_fixture(reason=reason)
    with pytest.raises(RuntimeError, match="did not complete"):
        example.promotion_delivery(result)


def test_failed_incumbent_cannot_be_exported_as_completed(example):
    result = _decision_fixture(
        incumbent=ExecutionEvidence("incumbent", "failed", error="fixture missing baseline")
    )
    with pytest.raises(RuntimeError, match="did not complete"):
        example.promotion_delivery(result)


def test_failed_candidate_cannot_be_promoted_or_select_foreign_bytes(example):
    result = _decision_fixture(promoted=True, selected="candidate")
    result.selected_version = result.candidate_version
    with pytest.raises(RuntimeError, match="cannot be promoted"):
        example.promotion_delivery(result)
    result = _decision_fixture(selected_version=SimpleNamespace(version_id="foreign"))
    with pytest.raises(RuntimeError, match="contradicts"):
        example.promotion_delivery(result)


def test_complete_comparison_still_rejects_evaluator_mismatch(example):
    result = _decision_fixture(
        reason="tie",
        candidate=ExecutionEvidence(
            "candidate", "complete", evaluator_digest="different", score=0.4
        ),
    )
    with pytest.raises(RuntimeError, match="did not complete"):
        example.promotion_delivery(result)


def test_cached_resume_rejects_failed_candidate_without_redispatch_and_audits_baseline_once(
    example, tmp_path
):
    # Constructed receipts exercise the real journal/repository boundary. No
    # provider, optimizer or candidate process is started by this fixture.
    token, run_id = "fixture-protected-access", "resume-fixture"
    repository = RunRepository(tmp_path / "history", protected_access_token=token)
    repository.create_run(run_id, {"fixture": True})
    adapter = ConfigurationArtifactAdapter(
        repository,
        run_id,
        policy=StructuredMutationPolicy(
            frozenset({ConfigSelector(("config", "harness", "system_prompt"))})
        ),
        method_id="fixture",
    )
    baseline = adapter.seed(example.seed_harness())
    material = example.seed_harness()
    material["config"]["harness"]["system_prompt"] += " Reflect on public examples."
    challenger = adapter.materialize_workflow(baseline, material, "challenger")
    dispatched = []
    refusal = "fixture provider refusal evidence; preserve literally"

    class Collector:
        def collect(self, version, candidate_id, **kwargs):
            dispatched.append((candidate_id, version.version_id))
            failed = candidate_id == "candidate"
            return ExecutionEvidence(
                candidate_id,
                "failed" if failed else "complete",
                artifact_digest=version.artifact_digest,
                evaluator_digest="configured-only" if failed else "resolved-config-plus-dataset",
                score=None if failed else 0.4,
                error=refusal if failed else None,
            )

    def collector(authority, *, resume=False, final=False):
        label = "final-held-out" if final else authority
        identity = {"fixture": label}
        return JournalEvidenceCollector(
            RepositoryEvidenceCollector(
                Collector(),
                repository,
                run_id=run_id,
                authority=authority,
                envelope=identity,
            ),
            SearchJournal(tmp_path / f"{label}-calls.json", identity, resume=resume),
            repository,
            run_id,
            authority,
            access_token=token if authority == "promotion" else None,
        )

    search_requests = [
        (baseline, "search-1"),
        (challenger, "search-2"),
        (baseline, "search-3"),
        (challenger, "search-4"),
    ]
    first_search = collector("search")
    for version, label in search_requests:
        first_search.collect(version, label)
    first_search.journal.finish()
    first_promotion = collector("promotion")
    first_promotion.collect(baseline, "incumbent")
    first_promotion.collect(challenger, "candidate")
    first_promotion.journal.finish()
    saved_calls = list(dispatched)
    saved_journals = {path: path.read_bytes() for path in tmp_path.glob("*-calls.json")}

    resumed_search = collector("search", resume=True)
    for version, label in search_requests:
        resumed_search.collect(version, label)
    resumed_search.journal.finish()
    resumed = collector("promotion", resume=True)
    incumbent = resumed.collect(baseline, "incumbent")
    candidate = resumed.collect(challenger, "candidate")
    resumed.journal.finish()
    assert dispatched == saved_calls
    assert len(dispatched) == 6
    assert all(path.read_bytes() == data for path, data in saved_journals.items())
    assert candidate.status == "failed" and candidate.score is None and candidate.error == refusal

    result = WorkflowOptimizationResult(
        selected="incumbent",
        selected_version=baseline,
        reason="candidate_failed",
        method_id="fixture",
        incumbent_version=baseline,
        candidate_version=challenger,
        incumbent=incumbent,
        candidate=candidate,
        trial_count=4,
    )
    selected, outcome, summary = example.promotion_delivery(result)
    decision = repository.record_promotion(
        run_id=run_id,
        incumbent_execution_id=resumed.execution_id_for("incumbent"),
        candidate_execution_id=resumed.execution_id_for("candidate"),
        selected_version_id=result.selected_version.version_id,
        outcome=outcome,
        reason=result.reason,
        idempotency_key="final-promotion",
    )
    assert selected == "incumbent" and decision.outcome == "rejected"
    assert summary["candidate_promotion_error"] == refusal
    assert summary["candidate_promotion_score"] is None
    example.export_selected(repository, result.selected_version, tmp_path / "selected", adapter)
    exported = json.loads((tmp_path / "selected" / "manifest.json").read_text())
    assert exported["version"]["version_id"] == baseline.version_id

    final = collector("promotion", final=True)
    final.collect(result.selected_version, "final-held-out")
    final.journal.finish()
    audit = collector("promotion", resume=True, final=True)
    audit.collect(result.selected_version, "final-held-out")
    audit.journal.finish()
    assert dispatched == saved_calls + [("final-held-out", baseline.version_id)]

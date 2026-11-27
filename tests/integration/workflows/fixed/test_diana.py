"""YAML composes existing Diana boundaries for numeric and isolated source tasks."""

import hashlib
import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed.config import load_pipeline_config
from alphahebe.workflows.fixed.runtime import run_pipeline


class NumericExecutor:
    """Constructed benchmark collector boundary; no real benchmark is launched."""

    calls = []

    def __init__(self, envelope):
        self.envelope = envelope
        self.identity = {"fixture": "numeric-no-agreement", **envelope.public_identity()}

    def execute(self, payload, *, candidate_id, timeout_s=None):
        value = float(json.loads(payload.content)["config"]["system_prompt"])
        type(self).calls.append(
            (candidate_id, value, self.envelope.configuration["benchmark_name"])
        )
        return ExecutionEvidence(
            candidate_id,
            "complete",
            artifact_digest=hashlib.sha256(payload.content).hexdigest(),
            evaluator_digest=digest(self.identity),
            execution_digest=digest([candidate_id, value]),
            score=value,
            rewards=(value,),
            trajectory_refs=(f"constructed://{candidate_id}",),
        )


def numeric_executor(*, envelope, output_root):
    return NumericExecutor(envelope)


def changed_envelope_executor(*, envelope, output_root):
    from dataclasses import replace

    return NumericExecutor(replace(envelope, timeout_seconds=envelope.timeout_seconds + 1))


class FinalizationExecutor(NumericExecutor):
    """Constructed failures/scores; no benchmark, model or private data is used."""

    calls = []

    def execute(self, payload, *, candidate_id, timeout_s=None):
        evidence = super().execute(payload, candidate_id=candidate_id, timeout_s=timeout_s)
        name = self.envelope.configuration["benchmark_name"]
        mode = self.envelope.configuration.get("scorer_config", {}).get("fixture_mode")
        if name == "independent-private":
            if mode == "baseline-failed" and candidate_id == "incumbent":
                return replace(evidence, status="failed", score=None, error="MOCK baseline failure")
            if mode == "candidate-failed" and candidate_id == "candidate":
                return replace(evidence, status="failed", score=None, error="MOCK provider refusal")
            if mode == "mismatch" and candidate_id == "candidate":
                return replace(evidence, evaluator_digest="MOCK changed evaluator")
            if mode == "retained":
                return replace(evidence, score=5 if candidate_id == "incumbent" else 10)
        if name == "private-post-selection" and mode == "audit-failed":
            return replace(evidence, status="failed", score=None, error="MOCK audit failure")
        return evidence


def finalization_executor(*, envelope, output_root):
    return FinalizationExecutor(envelope)


def finalization_recipe(tmp_path, mode="promoted"):
    data = recipe(tmp_path)
    options = data["task"]["options"]
    options["final_audit"] = leaf("private-post-selection")
    for spec in [
        *options["splits"]["train"].values(),
        *options["splits"]["selection"].values(),
        options["promotion"],
        options["final_audit"],
    ]:
        spec["executor"] = executor_binding(f"{__name__}:finalization_executor")
        spec["envelope"]["configuration"]["scorer_config"] = {"fixture_mode": mode}
    return data


@pytest.mark.parametrize(
    "mode,expected_value", [("promoted", 20), ("retained", 90), ("candidate-failed", 90)]
)
def test_diana_final_audit_and_export_follow_actual_selection_and_resume_once(
    tmp_path, mode, expected_value
):
    FinalizationExecutor.calls = []
    data = finalization_recipe(tmp_path, mode)
    result = run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    decision = result["acceptance"]
    assert result["search_selected"] == "candidate-0001"
    assert result["selected"] == ("candidate-0001" if mode == "promoted" else "baseline")
    assert decision["promoted"] == (mode == "promoted")
    assert decision["final_audit"]["score"] == expected_value
    assert FinalizationExecutor.calls[-1] == (
        "final-audit",
        expected_value,
        "private-post-selection",
    )
    assert sum(name == "private-post-selection" for _, _, name in FinalizationExecutor.calls) == 1
    if mode == "candidate-failed":
        assert result["completion_status"] == "completed_with_rejected_candidate"
        assert decision["after"] is None and decision["candidate_status"] == "failed"
        assert decision["candidate_error"] == "MOCK provider refusal"
    output = tmp_path / "run"
    selected = json.loads((output / "selected.json").read_text())
    assert json.loads(selected["agent.json"])["config"]["system_prompt"] == str(expected_value)
    manifest = json.loads((output / "selected/manifest.json").read_text())
    payload = (output / "selected/payload.bin").read_bytes()
    assert manifest["version"]["version_id"] == result["selected_version"]
    assert manifest["version"]["artifact_digest"] == result["artifact_digest"]
    assert hashlib.sha256(payload).hexdigest() == result["artifact_digest"]
    assert json.loads(payload)["config"]["system_prompt"] == str(expected_value)
    token = (output / "private/history-access").read_text()
    repository = RunRepository(output / "history", protected_access_token=token)
    assert repository.current_version("diana-yaml") == result["selected_version"]
    promotions = repository.list_promotions("diana-yaml")
    assert len(promotions) == 1
    assert promotions[0].outcome == ("rejected" if mode == "candidate-failed" else mode)
    audit = repository.get_execution(decision["final_audit"]["execution_id"])
    assert audit.artifact_version_id == result["selected_version"]
    assert audit.evidence_ref is None and audit.protected_evidence_ref is None
    assert "private-post-selection" not in (output / "private/search-result.json").read_text()
    saved_calls = list(FinalizationExecutor.calls)
    executions = repository.list_executions("diana-yaml")
    saved_export = {path: path.read_bytes() for path in (output / "selected").iterdir()}
    data["run"]["resume"] = True
    assert run_pipeline(save_recipe(tmp_path, data), session=Session([])) == result
    assert FinalizationExecutor.calls == saved_calls
    assert repository.list_executions("diana-yaml") == executions
    assert repository.list_promotions("diana-yaml") == promotions
    assert all(path.read_bytes() == content for path, content in saved_export.items())


@pytest.mark.parametrize(
    "mode,match",
    [
        ("baseline-failed", "incumbent"),
        ("mismatch", "different evaluator"),
        ("audit-failed", "final audit"),
    ],
)
def test_diana_finalization_failures_do_not_publish_a_success(tmp_path, mode, match):
    FinalizationExecutor.calls = []
    with pytest.raises(RuntimeError, match=match):
        run_pipeline(
            save_recipe(tmp_path, finalization_recipe(tmp_path, mode)), session=Session([20, 30])
        )
    assert not (tmp_path / "run/result.json").exists()


@pytest.mark.parametrize("field", ["projection", "public_input", "training_guidance"])
def test_final_audit_cannot_project_protected_evidence_into_search(tmp_path, field):
    data = finalization_recipe(tmp_path)
    data["task"]["options"]["final_audit"][field] = {}
    FinalizationExecutor.calls = []
    with pytest.raises(ValueError, match="training projection"):
        run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert FinalizationExecutor.calls == []


def test_final_audit_requires_independent_promotion(tmp_path):
    data = finalization_recipe(tmp_path)
    data["acceptance"]["promotion"] = "disabled"
    del data["task"]["options"]["promotion"]
    FinalizationExecutor.calls = []
    with pytest.raises(ValueError, match="requires independent promotion"):
        run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert FinalizationExecutor.calls == []


@pytest.mark.parametrize("change", ["configuration", "payload", "version"])
def test_finalized_diana_resume_rejects_changed_audit_or_export(tmp_path, change):
    FinalizationExecutor.calls = []
    data = finalization_recipe(tmp_path)
    run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    saved_calls = list(FinalizationExecutor.calls)
    data["run"]["resume"] = True
    if change == "configuration":
        data["task"]["options"]["final_audit"]["envelope"]["configuration"]["scorer_config"][
            "fixture_mode"
        ] = "changed"
    elif change == "payload":
        (tmp_path / "run/selected/payload.bin").write_bytes(b"MOCK corrupted bytes")
    else:
        path = tmp_path / "run/selected/manifest.json"
        manifest = json.loads(path.read_text())
        manifest["version"]["version_id"] = "foreign-version"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="configuration changed|selected export"):
        run_pipeline(save_recipe(tmp_path, data), session=Session([]))
    assert FinalizationExecutor.calls == saved_calls


class Session:
    identity = {"backend": "constructed-yaml-diana-test"}

    def __init__(self, values, *, source=False):
        self.values, self.source = values, source
        self.finished = False

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        tool = {entry.name: entry.handler for entry in tools}
        tool["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tool["begin_parent_iteration"]({"parent_id": "baseline"})
        if self.source:
            trace = step["evidence"]["examples"][0]["execution"]["traces"][0]
            assert trace["problem"] == "Compute 2+3"
            assert "ground_truth" not in trace
            assert "score_metadata" not in trace
        diagnosis = tool["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "Measured objective can improve",
                "hypothesis": "Change allowed artifact",
                "proposed_change": "Change configured mutable field",
                "validation_plan": "Repeat same envelope",
            }
        )["diagnosis_id"]
        current = None
        for value in self.values:
            if self.source:
                files = {"agent.py": source_program(value)}
            else:
                config = {
                    "name": "direct_llm",
                    "version": "fixture",
                    "config": {"model": "unused", "system_prompt": str(value)},
                }
                files = {"agent.json": json.dumps(config)}
            if current is None:
                current = tool["propose_candidate"](
                    {
                        "parent_id": "baseline",
                        "files": files,
                        "diagnosis_id": diagnosis,
                        "rationale": "Measured hypothesis",
                    }
                )["candidate_id"]
            else:
                current = tool["revise_candidate"](
                    {
                        "candidate_id": current,
                        "files": files,
                        "rationale": "Continue configured search",
                    }
                )["candidate_id"]
            result = tool["evaluate_candidate"]({"candidate_id": current})
            assert result["search_score"]["repair_fraction"] is None
            assert result["preservation_audit"]["status"] == "not_run"
        assert (
            tool["begin_parent_iteration"]({"parent_id": "baseline"})["reason"] == "max_iterations"
        )
        self.finished = True
        return OptimizerSessionResult("done", {}, (), self.identity)


def source_program(answer):
    return f"""import json, sys
task = json.load(sys.stdin)
assert "ground_truth" not in task and "answer" not in task
print(json.dumps({{"answer": {str(answer)!r}}}))
"""


def executor_binding(reference=None):
    return {
        "factory": reference or f"{__name__}:numeric_executor",
        "inject": {"envelope": "envelope", "output_root": "output_root"},
    }


def leaf(name="continuous", *, factory=None):
    return {
        "envelope": {"configuration": {"benchmark_name": name, "scorer_name": "numeric"}},
        "executor": executor_binding(factory),
    }


def recipe(tmp_path, *, revisions=1):
    return {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "diana-yaml", "output": str(tmp_path / "run")},
        "models": {
            "optimizer": {
                "provider": "openai",
                "model": "constructed-unused",
                "api_key_env": "UNUSED_FIXTURE_KEY",
            }
        },
        "task": {
            "adapter": "diana",
            "objective": "Minimize numeric objective",
            "options": {
                "splits": {"train": {"one": leaf()}, "selection": {"one": leaf()}},
                "promotion": leaf("independent-private"),
            },
        },
        "candidate": {
            "kind": "configuration",
            "options": {
                "setup": {
                    "factory": "alphahebe.workflows.fixed.tasks.diana:configuration_candidate",
                    "kwargs": {
                        "agent": {
                            "name": "direct_llm",
                            "version": "fixture",
                            "config": {"model": "unused", "system_prompt": "90"},
                        },
                        "mutable_paths": [["config", "system_prompt"]],
                    },
                    "inject": {
                        "repository": "repository",
                        "run_id": "run_id",
                        "output": "output",
                        "resume": "resume",
                    },
                }
            },
        },
        "execution": {"timeout_seconds": 30},
        "search": {
            "method": "meta-harness",
            "iterations": 1,
            "max_trials": 5,
            "revision": {"strategy": "sequential-repair", "max_revisions": revisions},
            "scoring": {"quality_direction": "minimize"},
            "batches": {"reflection_size": 1, "extra_size": 0, "use_merge": False},
        },
        "acceptance": {"promotion": "independent"},
    }


def save_recipe(tmp_path, data):
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_pipeline_config(path)


def test_yaml_numeric_diana_single_task_minimization_and_protected_promotion(tmp_path):
    NumericExecutor.calls = []
    config = save_recipe(tmp_path, recipe(tmp_path))
    session = Session([20, 30])
    result = run_pipeline(config, session=session)
    assert session.finished
    assert result["selected"] == "candidate-0001"
    assert result["search_score"] == 20
    assert result["acceptance"]["promoted"]
    assert result["acceptance"]["reason"] == "lower_promotion_score"
    assert (result["acceptance"]["before"], result["acceptance"]["after"]) == (90, 20)
    assert NumericExecutor.calls[-2:] == [
        ("incumbent", 90, "independent-private"),
        ("candidate", 20, "independent-private"),
    ]
    private = tmp_path / "run" / "private"
    journal = json.loads((private / "search-result.json").read_text())
    assert "independent-private" not in str(journal)
    key = (private / "history-access").read_text()
    repository = RunRepository(tmp_path / "run" / "history", protected_access_token=key)
    protected = [
        row
        for row in repository.list_executions("diana-yaml")
        if row.envelope["authority"] == "promotion"
    ]
    assert len(protected) == 2
    assert all(row.evidence_ref is None for row in protected)
    count = len(NumericExecutor.calls)
    resumed = recipe(tmp_path)
    resumed["run"]["resume"] = True
    config = save_recipe(tmp_path, resumed)

    class NoSession:
        identity = Session.identity

        def run(self, *args, **kwargs):
            pytest.fail("Completed YAML search must restore without optimizer calls")

    restored = run_pipeline(config, session=NoSession())
    assert restored == result
    assert len(NumericExecutor.calls) == count


@pytest.mark.parametrize(
    "bad",
    [
        "selection-projection",
        "promotion-projection",
        "workers",
        "sampling",
        "envelope",
        "candidate-kind",
    ],
)
def test_unsupported_diana_capabilities_are_rejected_before_execution(tmp_path, bad):
    data = recipe(tmp_path)
    if bad == "selection-projection":
        data["task"]["options"]["splits"]["selection"]["one"]["public_input"] = {
            "protected": "must-not-project"
        }
    elif bad == "promotion-projection":
        data["task"]["options"]["promotion"]["projection"] = executor_binding()
    elif bad == "workers":
        data["execution"]["workers"] = 2
    elif bad == "sampling":
        data["task"]["options"]["splits"]["train"]["one"]["envelope"]["configuration"][
            "num_samples"
        ] = 3
    elif bad == "candidate-kind":
        data["candidate"]["kind"] = "source"
    else:
        data["task"]["options"]["splits"]["train"]["one"]["executor"] = executor_binding(
            f"{__name__}:changed_envelope_executor"
        )
    NumericExecutor.calls = []
    with pytest.raises(ValueError):
        run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert NumericExecutor.calls == []


def test_real_native_diana_source_yaml_runs_isolated_versions_without_agreement(tmp_path):
    pytest.importorskip("alphadiana.harness.base")
    active = tmp_path / "active"
    active.mkdir()
    original = source_program(0)
    (active / "agent.py").write_text(original)

    def git(*args):
        return subprocess.check_output(["git", "-C", str(active), *args], text=True).strip()

    git("init")
    git("add", "agent.py")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    data = recipe(tmp_path, revisions=0)
    data["candidate"] = {
        "kind": "source",
        "options": {
            "setup": {
                "factory": "alphahebe.workflows.fixed.tasks.diana:source_candidate",
                "kwargs": {
                    "workspace": str(active),
                    "revision": git("rev-parse", "HEAD"),
                    "mutable_files": ["agent.py"],
                },
                "inject": {
                    "repository": "repository",
                    "run_id": "run_id",
                    "output": "output",
                    "resume": "resume",
                },
            }
        },
    }
    data["search"]["scoring"]["quality_direction"] = "maximize"
    data["search"]["max_trials"] = 4
    data["task"]["options"]["splits"]["train"]["one"]["projection"] = {
        "factory": "alphahebe.workflows.fixed.tasks.diana:training_projection",
        "inject": {"collector": "collector", "executor": "executor"},
    }
    for key, spec in [
        ("train", data["task"]["options"]["splits"]["train"]["one"]),
        ("selection", data["task"]["options"]["splits"]["selection"]["one"]),
        ("promotion", data["task"]["options"]["promotion"]),
    ]:
        spec["envelope"]["configuration"] = {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {
                "problems": [{"id": key, "problem": "Compute 2+3", "answer": "5"}]
            },
            "task_retries": 0,
        }
        spec["executor"] = executor_binding(
            "alphahebe.integrations.diana.harnesses.source:SourceDianaExecutor"
        )
        spec["executor"]["kwargs"] = {"argv": ["{python}", "agent.py"], "trusted_source": True}
        spec["executor"]["inject"]["materializer"] = "materializer"
    result = run_pipeline(save_recipe(tmp_path, data), session=Session([5], source=True))
    assert result["acceptance"]["promoted"]
    assert result["search_score"] == 1
    assert result["trials_used"] == 4
    assert (active / "agent.py").read_text() == original
    assert git("status", "--porcelain") == ""


@pytest.mark.parametrize("missing_baseline_marker", [False, True])
def test_diana_preflight_resume_reconstructs_only_unspent_initialization(
    tmp_path, monkeypatch, missing_baseline_marker
):
    original = NumericExecutor.__init__
    attempts = 0

    def fails_once(self, envelope):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("Constructed selection preflight unavailable")
        original(self, envelope)

    monkeypatch.setattr(NumericExecutor, "__init__", fails_once)
    NumericExecutor.calls = []
    data = recipe(tmp_path)
    with pytest.raises(RuntimeError, match="preflight unavailable"):
        run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert NumericExecutor.calls == []
    private = tmp_path / "run" / "private"
    assert json.loads((private / "phase.json").read_text()) == {"stage": "initializing"}
    journals = list(private.glob("diana-search-*.json"))
    assert len(journals) == 1
    assert json.loads(journals[0].read_text())["state"]["calls"] == []
    if missing_baseline_marker:
        (private / "diana-baseline.json").unlink()
    data["run"]["resume"] = True
    result = run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert result["selected"] == "candidate-0001"
    assert result["acceptance"]["promoted"]


def test_diana_completed_run_cannot_reseed_a_missing_baseline_marker(tmp_path):
    NumericExecutor.calls = []
    data = recipe(tmp_path)
    run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    count = len(NumericExecutor.calls)
    (tmp_path / "run" / "private" / "diana-baseline.json").unlink()
    data["run"]["resume"] = True
    with pytest.raises(FileNotFoundError, match="baseline marker"):
        run_pipeline(save_recipe(tmp_path, data), session=Session([20, 30]))
    assert len(NumericExecutor.calls) == count


def test_evox_projection_bridge_preserves_safe_metrics_and_search_authority(tmp_path):
    pytest.importorskip("alphadiana.harness.base")
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
    from alphahebe.workflows.fixed.tasks.diana import evox_training_projection, training_projection

    reference = "f" * 32
    (tmp_path / reference).mkdir()
    row = {
        "task_id": "numeric",
        "sample_index": 0,
        "problem": "Improve numeric objective",
        "predicted": "candidate source",
        "trajectory": [{"role": "assistant", "content": "candidate source"}],
        "score": 2.5,
        "correct": True,
        "ground_truth": "private-answer",
        "score_metadata": {
            "metrics": {"combined_score": 2.5, "validity": 1, "private_metric": 123},
            "candidate_error": "Measured training verdict",
            "private_rationale": "private-judgement",
        },
    }
    (tmp_path / reference / "result.json").write_text(
        json.dumps({"runtime": {"fixture": True}, "records": [row]})
    )
    evidence = ExecutionEvidence(
        "candidate",
        "complete",
        artifact_digest="a" * 64,
        score=2.5,
        rewards=(2.5,),
        trajectory_refs=("diana://" + reference,),
    )
    collector = SimpleNamespace(authority="search", evidence={"candidate": evidence})
    executor = SimpleNamespace(
        root=tmp_path,
        runtime={"fixture": True},
        envelope=EvaluationEnvelope(
            {"benchmark_name": "evox_problems", "scorer_name": "evox_problems"}
        ),
    )
    projection = evox_training_projection(collector=collector, executor=executor)
    projected = projection(evidence)
    example = projected["execution"]["examples"][0]
    assert example["metrics"] == {"combined_score": 2.5, "validity": 1}
    assert example["candidate_error"] == "Measured training verdict"
    assert "private-answer" not in json.dumps(projected)
    assert "private-judgement" not in json.dumps(projected)
    assert "private_metric" not in json.dumps(projected)
    collector.authority = "promotion"
    for factory in (training_projection, evox_training_projection):
        with pytest.raises(ValueError, match="Only search"):
            factory(collector=collector, executor=executor)


@pytest.mark.parametrize("installation", ["missing", "empty-submodule"])
def test_optional_diana_tests_skip_without_an_installed_runtime(tmp_path, installation):
    import sys
    from pathlib import Path

    # A checkout without initialized submodules exposes an importable namespace,
    # so importing the package name alone is not evidence of an installed runtime.
    script = """
import importlib.abc
import importlib.machinery
import sys
import pytest

class MissingRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'alphadiana' and sys.argv[1] == 'empty-submodule':
            spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
            spec.submodule_search_locations = [sys.argv[2]]
            return spec
        if fullname == 'alphadiana' or fullname.startswith('alphadiana.'):
            raise ModuleNotFoundError(fullname, name=fullname)

sys.meta_path.insert(0, MissingRuntime())
sys.exit(pytest.main([
    sys.argv[3], '-q', '-k',
    'test_real_native_diana_source_yaml_runs_isolated_versions_without_agreement '
    'or test_evox_projection_bridge_preserves_safe_metrics_and_search_authority',
]))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, installation, str(tmp_path), str(Path(__file__).resolve())],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 skipped" in result.stdout

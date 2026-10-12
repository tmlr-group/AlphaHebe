"""Bounded configuration serialization and optional real AFlow controller smoke."""

import copy
import json
import os

import pytest

from alphahebe.integrations.diana.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.diana.optimize import _aflow_policy, run
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.methods.aflow.contracts import AFlowTrialResult
from alphahebe.methods.aflow.search import run_aflow_search
from alphahebe.runs import RunRepository
from tests.integrations.diana.test_execution import model_endpoint as _model_endpoint

model_endpoint = _model_endpoint


@pytest.fixture
def configuration(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("aflow", {})
    adapter = ConfigurationArtifactAdapter(
        repository,
        "aflow",
        policy=StructuredMutationPolicy(frozenset({ConfigSelector(("config", "system_prompt"))})),
        method_id="aflow",
    )
    baseline = {
        "name": "direct_llm",
        "version": "fixture-v1",
        "config": {"model": "fixed", "system_prompt": "seed"},
    }
    return adapter, baseline


def test_serialized_configuration_proposals_preserve_authority(configuration):
    adapter, baseline = configuration
    assert adapter.deserialize_artifact(adapter.serialize_artifact(baseline)) == baseline
    child = copy.deepcopy(baseline)
    child["config"]["system_prompt"] = "improved"
    candidate, mutation = adapter.parse_artifact(baseline, json.dumps(child))
    assert candidate == child
    assert mutation.paths == ('["config", "system_prompt"]',)
    parent = adapter.seed(baseline)
    version = adapter.materialize_workflow(parent, candidate, "aflow-round-2")
    assert adapter.read_config(version) == child
    assert adapter.repository.list_attempts("aflow")[-1].method_id == "aflow"
    child["config"]["model"] = "unauthorized"
    with pytest.raises(PermissionError, match="outside"):
        adapter.parse_artifact(baseline, json.dumps(child))
    with pytest.raises(ValueError, match="differ"):
        adapter.parse_artifact(baseline, json.dumps(baseline))
    for invalid in ('"/tmp/private-config.json"', "[]", "null"):
        with pytest.raises(ValueError, match="requires exactly"):
            adapter.deserialize_artifact(invalid)


def test_aflow_configuration_policy_covers_native_harness_slots():
    policy = _aflow_policy([["config", "system_prompt"], ["config", "max_tokens"]])
    assert len(policy.allowed_selectors) == 2


@pytest.mark.parametrize(
    "paths",
    [
        None,
        [],
        "config.system_prompt",
        [["config"]],
        [["config", "model"]],
        [["name"]],
        [["config", "system_prompt"]] * 2,
    ],
)
def test_aflow_configuration_rejects_unsafe_or_ambiguous_paths(paths):
    with pytest.raises(ValueError, match="mutable_paths"):
        _aflow_policy(paths)


def test_aflow_resume_rejected_before_any_side_effect(tmp_path):
    config = {
        "method": "aflow",
        "artifact": {},
        "search": {},
        "promotion": {},
        "optimizer": {},
        "max_trials": 2,
    }
    with pytest.raises(ValueError, match="resume is not supported"):
        run(config, tmp_path / "new", resume=True)
    assert not (tmp_path / "new").exists()


def test_aflow_cli_composition_records_versions_and_independent_promotion(tmp_path, monkeypatch):
    from alphahebe.artifacts.workflow import WorkflowCandidateProposal
    from alphahebe.evidence import ExecutionEvidence
    from alphahebe.integrations.diana import optimize
    from alphahebe.methods.aflow import optimizer

    seen = []

    class Executor:
        def __init__(self, path, envelope):
            self.identity = {"authority": path.name}

    class Collector:
        def __init__(self, repository, executor):
            self.repository, self.executor = repository, executor

        def collect(self, version, candidate_id):
            candidate = json.loads(self.repository.load_payload(version.version_id).content)
            seen.append(self.executor.identity["authority"])
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=version.artifact_digest,
                score=float(candidate["config"]["system_prompt"] == "improved"),
            )

    class Method:
        method_id = "aflow"

        def __init__(self, **kwargs):
            self.adapter = kwargs["artifact_adapter"]
            assert kwargs["aflow_root"] == "trusted-upstream"

        def optimize(self, incumbent, *, budget, run_trial):
            child = copy.deepcopy(incumbent)
            child["config"]["system_prompt"] = "improved"
            run_trial.run(incumbent, candidate_id="initial")
            run_trial.run(child, candidate_id="child")
            return WorkflowCandidateProposal(
                "aflow", self.adapter.artifact_digest(incumbent), child
            )

    class Reflection:
        run_identity = {"provider": "fixture"}

    def envelope(task):
        return {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "benchmark_config": {"problems": [{"id": task, "problem": task, "answer": "5"}]},
            }
        }

    monkeypatch.setattr(optimize, "DianaExecutor", Executor)
    monkeypatch.setattr(optimize, "DianaEvidenceCollector", Collector)
    monkeypatch.setattr(optimizer, "AFlowWorkflowOptimizer", Method)
    config = {
        "method": "aflow",
        "artifact": {
            "kind": "configuration",
            "agent": {
                "name": "direct_llm",
                "version": "fixture",
                "config": {"system_prompt": "seed"},
            },
        },
        "search": envelope("train"),
        "promotion": envelope("heldout"),
        "max_trials": 2,
        "optimizer": {"root": "trusted-upstream", "mutable_paths": [["config", "system_prompt"]]},
    }
    result = run(config, tmp_path / "run", reflection=Reflection())
    assert result["promoted"]
    assert seen == ["search", "search", "promotion", "promotion"]
    assert (tmp_path / "run/selected/payload.bin").exists()
    repository = RunRepository(tmp_path / "run/history")
    assert len(repository.list_promotions("aflow")) == 1


def test_pinned_official_aflow_configuration_smoke(configuration, tmp_path):
    root = os.environ.get("ALPHAHEBE_AFLOW_ROOT")
    if not root:
        pytest.skip("optional AFlow checkout: set ALPHAHEBE_AFLOW_ROOT to the documented pin")
    adapter, baseline = configuration
    child = copy.deepcopy(baseline)
    child["config"]["system_prompt"] = "improved"

    class ProposalModel:
        def propose(self, messages):
            assert "allowlisted configuration paths" in messages[-1]["content"]
            return (
                "<modification>Improve the system prompt.</modification>"
                f"<graph>{json.dumps(child)}</graph><prompt></prompt>"
            )

    result = run_aflow_search(
        baseline,
        lambda candidate, label: AFlowTrialResult(
            label, label, float(candidate["config"]["system_prompt"] == "improved")
        ),
        artifact_adapter=adapter,
        aflow_root=root,
        optimizer_llm=ProposalModel(),
        workspace=tmp_path / "search",
        rounds=1,
        validation_rounds=1,
    )
    assert result.upstream_digest == (
        "bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009"
    )
    assert result.initial_score == 0
    assert result.best_score == 1
    assert result.best_candidate == child
    assert len(result.records) == 2


def test_pinned_aflow_cli_uses_real_diana_execution_and_protected_promotion(
    tmp_path, model_endpoint
):
    """Actual upstream and Diana, with only model text supplied by local fixtures."""
    from tests.integrations.diana.test_optimization import configuration

    root = os.environ.get("ALPHAHEBE_AFLOW_ROOT")
    if not root:
        pytest.skip("set ALPHAHEBE_AFLOW_ROOT to the documented official pin")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["method"] = "aflow"
    config["max_trials"] = 2
    config["optimizer"] = {
        "root": root,
        "mutable_paths": [["config", "system_prompt"]],
        "rounds": 1,
        "validation_rounds": 1,
    }
    child = copy.deepcopy(config["artifact"]["agent"])
    child["config"]["system_prompt"] = "Perform addition"

    class ProposalModel:
        run_identity = {"provider": "deterministic-aflow-text-fixture"}

        def __init__(self):
            self.calls = []

        def propose(self, messages):
            self.calls.append(messages)
            return (
                "<modification>Improve the system prompt.</modification>"
                f"<graph>{json.dumps(child)}</graph><prompt></prompt>"
            )

    reflection = ProposalModel()
    output = tmp_path / "run"
    result = run(config, output, reflection=reflection)
    assert result["promoted"] is True
    assert result["trial_count"] == 2
    assert len(requests) == 4  # two search trials, independent incumbent/candidate promotion
    assert reflection.calls
    assert "Add 2 and 3" not in json.dumps(reflection.calls)
    assert json.loads((output / "selected/payload.bin").read_bytes()) == child
    repository = RunRepository(output / "history")
    executions = repository.list_executions("aflow")
    assert [record.envelope["authority"] for record in executions] == [
        "search",
        "search",
        "promotion",
        "promotion",
    ]
    assert all(record.status == "complete" for record in executions)
    for record in executions:
        if record.envelope["authority"] == "search":
            assert repository.load_execution_evidence(record.execution_id)["score"] in {0, 1}
        else:
            with pytest.raises(PermissionError):
                repository.load_execution_evidence(record.execution_id)
    snapshot = json.loads((output / "private/search-result.json").read_text())
    assert snapshot["search_record"]["aflow_source_digest"] == (
        "bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009"
    )
    assert len(repository.list_promotions("aflow")) == 1
    before = len(requests), len(reflection.calls)
    with pytest.raises(ValueError, match="resume is not supported"):
        run(config, output, resume=True, reflection=reflection)
    assert (len(requests), len(reflection.calls)) == before

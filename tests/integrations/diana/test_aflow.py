"""Bounded configuration serialization and optional real AFlow controller smoke."""

import copy
import json
import os

import pytest

from alphahebe.integrations.diana.artifacts import ConfigurationArtifactAdapter
from alphahebe.integrations.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.methods.aflow.contracts import AFlowTrialResult
from alphahebe.methods.aflow.search import run_aflow_search
from alphahebe.runs import RunRepository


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

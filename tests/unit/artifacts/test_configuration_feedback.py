"""Configuration tools explain their existing scope without granting wider edits."""

import copy
import json
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.optimization.lifecycle.proposal.mutation import WorkflowMutation
from alphahebe.runs import RunRepository


@pytest.fixture
def configuration(tmp_path):
    repository = RunRepository(tmp_path)
    repository.create_run("feedback", {})
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "x"))}))
    adapter = ConfigurationArtifactAdapter(repository, "feedback", policy=policy)
    parent = {
        "name": "numeric-demo",
        "version": "1",
        "config": {"x": 0, "fixed": {"items": ["before-sentinel", 7]}},
    }
    return repository, adapter, ConfigurationFileAdapter(adapter, adapter.validate_artifact), parent


def test_read_candidate_exposes_trusted_scope_in_the_actual_file_tool_format(configuration):
    _, adapter, view, parent = configuration
    edit_policy = SimpleNamespace(
        identity={"protocol": "caller-text-edit-policy-v1"}, instructions=""
    )
    state = SimpleNamespace(
        _candidate=lambda name: {"files": view.files(parent)},
        owner=SimpleNamespace(adapter=view, edit_policy=edit_policy),
    )
    result = WorkflowMutation(state).read_candidate({"candidate_id": "baseline"})
    guidance = result["proposal_instructions"]
    assert 'files["agent.json"]' in guidance
    assert '["config", "x"]' in guidance
    assert "Keep name, version and every non-allowlisted field unchanged" in guidance
    assert "<graph>" not in guidance and "<prompt>" not in guidance
    assert "before-sentinel" not in guidance
    assert result["files"] == view.files(parent)
    # The old proposer retains its own envelope format and the same mutation scope.
    assert "<graph>" in adapter.proposal_instructions()
    assert '["config", "x"]' in adapter.proposal_instructions()


@pytest.mark.parametrize(
    ("kind", "path"),
    [
        ("version", ["version"]),
        ("name", ["name"]),
        ("nested", ["config", "fixed", "items", 0]),
        ("removed", ["config", "fixed"]),
        ("added", ["config", "extra/key~"]),
    ],
)
def test_forbidden_change_reports_paths_without_values_or_materialization(
    configuration, kind, path
):
    repository, adapter, view, parent = configuration
    version = adapter.seed(parent)
    before = copy.deepcopy(parent)
    candidate = copy.deepcopy(parent)
    candidate["config"]["x"] = 1
    if kind in {"version", "name"}:
        candidate[kind] = "after-sentinel"
    elif kind == "nested":
        candidate["config"]["fixed"]["items"][0] = "after-sentinel"
    elif kind == "removed":
        del candidate["config"]["fixed"]
    else:
        candidate["config"]["extra/key~"] = "after-sentinel"
    with pytest.raises(CandidateValidationError) as caught:
        view.rebuild(parent, {"agent.json": json.dumps(candidate)})
    message = str(caught.value)
    assert 'Allowed JSON paths: [["config", "x"]]' in message
    assert "Forbidden changed JSON paths: " + json.dumps([path]) in message
    assert "Keep name, version and every non-allowlisted field unchanged" in message
    assert "before-sentinel" not in message and "after-sentinel" not in message
    assert parent == before
    assert repository.list_versions("feedback") == (version,)
    # Correcting only the forbidden field retains the existing ordinary success path.
    valid = copy.deepcopy(parent)
    valid["config"]["x"] = 1
    assert view.rebuild(parent, {"agent.json": json.dumps(valid)}) == valid
    assert repository.list_versions("feedback") == (version,)

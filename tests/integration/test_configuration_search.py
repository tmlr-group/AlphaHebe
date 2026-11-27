"""Configuration proposals retain native CAS identity and bounded mutation policy."""

import json

import pytest

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.runs import RunRepository


def test_configuration_file_view_rejects_scope_and_semantic_changes(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("one", {"purpose": "synthetic config contract"})
    adapter = ConfigurationArtifactAdapter(
        repository,
        "one",
        policy=StructuredMutationPolicy(frozenset({ConfigSelector(("config", "steps"))})),
    )

    def validate(material):
        steps = material["config"]["steps"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= 3:
            raise ValueError("Require one to three steps")

    files = ConfigurationFileAdapter(adapter, validate)
    seed = {"name": "synthetic", "version": "1", "config": {"steps": ["plan"], "fixed": 1}}
    baseline = adapter.seed(seed)
    assert files.candidate_digest(seed) == baseline.artifact_digest
    proposal = json.loads(files.files(seed)["agent.json"])
    proposal["config"]["steps"] = ["plan", "solve"]
    changed = files.rebuild(seed, {"agent.json": json.dumps(proposal)})
    version = adapter.materialize_workflow(baseline, changed, "candidate")
    assert adapter.read_config(version) == changed
    assert version.parent_version_ids == (baseline.version_id,)
    assert repository.load_payload(version.version_id).codec == "alphahebe.configuration"
    assert seed["config"]["steps"] == ["plan"]

    for bad in (
        {"solver.py": "print('not a harness')"},
        {"agent.json": "invalid JSON"},
        {"agent.json": files.files(seed)["agent.json"]},
        {"agent.json": json.dumps({**proposal, "name": "other"})},
        {"agent.json": json.dumps({**proposal, "config": {"steps": [], "fixed": 1}})},
        {"agent.json": json.dumps({**proposal, "config": {"steps": ["x"], "fixed": 2}})},
    ):
        with pytest.raises(CandidateValidationError):
            files.rebuild(seed, bad)

    invalid_parent = {**seed, "config": {"steps": [], "fixed": 1}}
    with pytest.raises(ValueError, match="one to three") as error:
        files.rebuild(invalid_parent, files.files(seed))
    assert not isinstance(error.value, CandidateValidationError)

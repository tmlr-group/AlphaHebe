"""Standalone configuration identity is distinct from historical Diana material."""

import base64
import copy
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter, ConfigurationCodec
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.runs import RunRepository


def test_canonical_structured_pickle_and_explicit_historical_refusal():
    from alphahebe.artifacts import structured as owner

    original = ConfigSelector(("config", "x"))
    restored = pickle.loads(pickle.dumps(original))
    assert type(restored) is owner.ConfigSelector and restored == original
    # Actual protocol-4 ConfigSelector pickle produced by the frozen 1e2bb45
    # source. This trusted fixture is not permission to unpickle user input.
    saved = base64.b64decode(
        "gASVTgAAAAAAAACMIWFscGhhaGViZS5pbnRlZ3JhdGlvbnMuc3RydWN0dXJlZJSMDkNvbmZp"
        "Z1NlbGVjdG9ylJOUKYGUXZSMBmNvbmZpZ5SMAXiUhpRhYi4="
    )
    with pytest.raises(ModuleNotFoundError, match="alphahebe.integrations.structured"):
        pickle.loads(saved)


def test_neutral_payload_and_historical_diana_payload_keep_distinct_identities():
    from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec

    value = {"name": "numeric-demo", "version": "1", "config": {"x": 0}}
    neutral, diana = ConfigurationCodec(), DianaAgentConfigCodec()
    new, old = neutral.dump(value), diana.dump(value)
    expected = b'{"config":{"x":0},"name":"numeric-demo","version":"1"}'
    assert new.content == old.content == expected
    assert (new.provider, new.schema_version, new.codec, new.codec_version) == (
        "alphahebe",
        "alphahebe.configuration.v1",
        "alphahebe.configuration",
        "1",
    )
    assert (old.provider, old.schema_version, old.codec, old.codec_version) == (
        "alphadiana",
        "alphadiana.agent-config.v1",
        "alphadiana.agent-config",
        "1",
    )
    assert neutral.load(new) == diana.load(old) == value
    with pytest.raises(ValueError, match="payload codec"):
        neutral.load(old)
    with pytest.raises(ValueError, match="payload codec"):
        diana.load(new)


def test_allowlisted_configuration_changes_retain_canonical_lineage(tmp_path):
    repository = RunRepository(tmp_path)
    repository.create_run("numeric", {})
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "x"))}))
    adapter = ConfigurationArtifactAdapter(repository, "numeric", policy=policy)
    initial = {"name": "numeric-demo", "version": "1", "config": {"x": 0, "fixed": 7}}
    parent = adapter.seed(initial)
    proposal = copy.deepcopy(initial)
    proposal["config"]["x"] = 2
    candidate = adapter.materialize_workflow(parent, proposal, "candidate")
    assert candidate.parent_version_ids == (parent.version_id,)
    assert adapter.read_config(candidate) == proposal
    assert repository.load_payload(candidate.version_id).provider == "alphahebe"
    assert adapter.read_config(parent) == initial
    outside = copy.deepcopy(proposal)
    outside["config"]["fixed"] = 9
    with pytest.raises(PermissionError, match="outside its mutation allowlist"):
        adapter.materialize_workflow(parent, outside, "forbidden")
    assert len(repository.list_versions("numeric")) == 2


def test_diana_native_guard_remains_provider_owned(tmp_path):
    from alphahebe.integrations.diana.runtime.artifacts import (
        ConfigurationArtifactAdapter as DianaConfigurationAdapter,
    )

    repository = RunRepository(tmp_path)
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "model"))}))
    initial = {"name": "pi", "version": "1", "config": {"model": "original"}}
    proposed = {"name": "pi", "version": "1", "config": {"model": "different"}}
    for run_id, cls in (
        ("neutral", ConfigurationArtifactAdapter),
        ("diana", DianaConfigurationAdapter),
    ):
        repository.create_run(run_id, {})
        adapter = cls(repository, run_id, policy=policy)
        parent = adapter.seed(initial)
        if run_id == "diana":
            with pytest.raises(PermissionError, match="runtime and model bindings are immutable"):
                adapter.materialize_workflow(parent, proposed, "changed")
        else:
            # A neutral configuration merely named "pi" is not an implicit
            # Diana harness. Its declared mutation policy is its authority.
            changed = adapter.materialize_workflow(parent, proposed, "changed")
            assert adapter.read_config(changed) == proposed


def test_numeric_example_seed_and_measurement_have_no_diana_import(tmp_path):
    example = (
        Path(__file__).resolve().parents[3]
        / "tests/fixtures/legacy_examples/workflows/fixed/numeric_demo.py"
    )
    code = """
import importlib.abc, json, runpy, sys
class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('alphahebe.integrations.diana') or fullname.split('.')[0] in {
            'alphadiana', 'alphaapollo', 'torch', 'transformers'
        }:
            raise AssertionError('optional provider imported: ' + fullname)
sys.meta_path.insert(0, Forbid())
from alphahebe.runs import RunRepository
repository = RunRepository(sys.argv[2])
repository.create_run('numeric', {})
example = runpy.run_path(sys.argv[1])
setup = example['setup'](repository, 'numeric')
adapter = setup['artifact_adapter'].adapter
version = adapter.seed(setup['incumbent'])
payload = repository.load_payload(version.version_id)
assert payload.provider == 'alphahebe'
outcome = example['executor']()(setup['incumbent'], {'target':2}, execution_id='one', timeout_s=1)
assert outcome['score'] == 14
print(json.dumps({'provider':payload.provider, 'score':outcome['score']}))
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(example), str(tmp_path / "history")],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout) == {"provider": "alphahebe", "score": 14}


@pytest.mark.parametrize("serialized_x", ["2", "2.0", "2.0000000000000000"])
def test_unchanged_configuration_feedback_requires_a_real_value_change(tmp_path, serialized_x):
    repository = RunRepository(tmp_path)
    repository.create_run("numeric", {})
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "x"))}))
    adapter = ConfigurationArtifactAdapter(repository, "numeric", policy=policy)
    parent = {"name": "numeric-demo", "version": "1", "config": {"x": 2}}
    adapter.seed(parent)
    serialized = '{"name":"numeric-demo","version":"1","config":{"x":' + serialized_x + "}}"
    with pytest.raises(ValueError, match="numerically equal values do not count"):
        adapter.parse_artifact(parent, serialized)
    assert len(repository.list_versions("numeric")) == 1
    changed = {**parent, "config": {"x": 2.0000000000000004}}
    actual, mutation = adapter.parse_artifact(parent, json.dumps(changed))
    assert actual == changed and mutation.kind == "configuration"
    assert parent["config"]["x"] == 2
    assert len(repository.list_versions("numeric")) == 1

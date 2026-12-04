"""Native/serialized material parity and one owner for private evaluator inputs."""

import copy

import pytest
import yaml

from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.diana.runtime.artifacts import (
    ConfigurationArtifactAdapter,
    DianaAgentConfigCodec,
)
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.runs import RunRepository


def test_native_typed_and_serialized_material_have_identical_digest(tmp_path):
    from alphadiana.workflows.config.experiment_config import ExperimentConfig

    codec = DianaAgentConfigCodec()
    native = ExperimentConfig(
        benchmark_name="custom",
        scorer_name="exact_match",
        agent_name="direct_llm",
        agent_version="model-v1",
        agent_config={"model": "model-v1", "system_prompt": "seed"},
        benchmark_config={"problems": [{"id": "private", "problem": "public", "answer": "hidden"}]},
    )
    material = codec.load(native)
    serialized = tmp_path / "agent.yaml"
    serialized.write_text(yaml.safe_dump(material))
    assert codec.dump(codec.load(serialized)) == codec.dump(material)
    assert b"hidden" not in codec.dump(material).content
    assert "benchmark_config" not in material


def test_evaluation_is_frozen_and_cannot_override_agent_or_outputs():
    settings = {
        "benchmark_name": "custom",
        "scorer_name": "exact_match",
        "benchmark_config": {"problems": [{"id": "one", "problem": "Q", "answer": "A"}]},
    }
    envelope = EvaluationEnvelope(settings)
    identity = envelope.public_identity()
    settings["benchmark_config"]["problems"][0]["answer"] = "changed"
    assert envelope.public_identity() == identity
    assert envelope.configuration["benchmark_config"]["problems"][0]["answer"] == "A"
    for key in ("agent_name", "agent_config", "output_dir", "run_id", "redo_all"):
        with pytest.raises(ValueError, match="may not override"):
            EvaluationEnvelope({**copy.deepcopy(settings), key: "override"})


def test_material_identity_cannot_be_mutation_allowlisted(tmp_path):
    repo = RunRepository(tmp_path / "history")
    repo.create_run("unit", {})
    with pytest.raises(ValueError, match="identity is immutable"):
        ConfigurationArtifactAdapter(
            repo,
            "unit",
            policy=StructuredMutationPolicy(frozenset({ConfigSelector(("name",))})),
        )


def test_material_rejects_evaluator_fields():
    with pytest.raises(ValueError, match="requires exactly"):
        DianaAgentConfigCodec().load(
            {
                "name": "direct_llm",
                "version": "model-v1",
                "config": {},
                "scorer_name": "always_pass",
            }
        )


def test_scorer_credentials_are_referenced_but_never_stored(monkeypatch):
    monkeypatch.setenv("HLE_JUDGE_KEY", "private-value")
    envelope = EvaluationEnvelope(
        {
            "benchmark_name": "hle_verified",
            "scorer_name": "hle_verified",
        },
        scorer_credential_env={"api_key": "HLE_JUDGE_KEY"},
    )
    identity = envelope.public_identity()
    assert identity["scorer_credential_env_names"] == {"api_key": "HLE_JUDGE_KEY"}
    assert "private-value" not in repr(envelope)
    assert "private-value" not in str(identity)
    with pytest.raises(ValueError, match="only inject credential fields"):
        EvaluationEnvelope(
            {
                "benchmark_name": "hle_verified",
                "scorer_name": "hle_verified",
            },
            scorer_credential_env={"judge_model": "HLE_JUDGE_KEY"},
        )

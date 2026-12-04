"""A deterministic numeric objective for checking YAML composition without model calls."""

from alphahebe.artifacts.configuration import ConfigurationArtifactAdapter
from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
from alphahebe.integrations.bindings.prompt_workflow import PromptFileAdapter


def setup(repository, run_id):
    policy = StructuredMutationPolicy(frozenset({ConfigSelector(("config", "x"))}))
    adapter = ConfigurationArtifactAdapter(repository, run_id, policy=policy, method_id="numeric")
    incumbent = {"name": "numeric-demo", "version": "1", "config": {"x": 0}}
    return {
        "candidate_kind": "configuration",
        "incumbent": incumbent,
        "artifact_adapter": ConfigurationFileAdapter(adapter, adapter.validate_artifact),
    }


def prompt_setup():
    return {"candidate_kind": "prompt", "incumbent": "0", "artifact_adapter": PromptFileAdapter()}


def dataset():
    return [{"task_id": "objective", "public_input": {"target": 2}}]


def executor():
    def execute(candidate, public_input, *, execution_id, timeout_s):
        x = float(candidate) if isinstance(candidate, str) else candidate["config"]["x"]
        return {
            "score": 10 + (x - public_input["target"]) ** 2,
            "evidence": {"result": {"x": x}, "execution_id": execution_id},
        }

    return execute


def promotion(result, scoring):
    # A repeated objective check is explicit; there is no held-out dataset in this demo.
    assert scoring["quality_direction"] == "minimize"
    value = result.candidate_config
    x = float(value) if isinstance(value, str) else value["config"]["x"]
    return {
        "status": "passed" if x == 2 else "rejected",
        "objective": "repeat-objective",
        "score": 10 + (x - 2) ** 2,
    }

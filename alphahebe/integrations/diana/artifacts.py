"""Diana-owned agent material and native execution-binding mutation policy."""

from collections.abc import Mapping
from pathlib import Path

from alphacore.json_codec import canonical_json_bytes as canonical_bytes

from alphahebe.artifacts import ArtifactPayload
from alphahebe.artifacts.configuration import (
    ConfigurationArtifactAdapter as BaseConfigurationArtifactAdapter,
)
from alphahebe.artifacts.configuration import (
    ConfigurationCodec,
    reject_inline_secrets,
)
from alphahebe.artifacts.configuration import (
    validate_configuration_candidate as validate_named_configuration,
)
from alphahebe.artifacts.structured import StructuredMutationPolicy


class DianaAgentConfigCodec(ConfigurationCodec):
    """Retain the historical Diana payload identity and typed public projection."""

    integration_id = "alphadiana.agent-config"
    provider = "alphadiana"
    payload_schema = "alphadiana.agent-config.v1"

    def load(self, source: object) -> dict:
        if not isinstance(source, (ArtifactPayload, str, Path, Mapping)):
            from alphadiana.workflows.config.experiment_config import ExperimentConfig

            if not isinstance(source, ExperimentConfig):
                raise TypeError("Expected agent mapping, YAML/JSON path or ExperimentConfig")
            source = {
                "name": source.agent_name,
                "version": source.agent_version,
                "config": source.agent_config,
            }
        return super().load(source)


class ConfigurationArtifactAdapter(BaseConfigurationArtifactAdapter):
    """Diana prompt/workflow adapter with the original codec and native guard."""

    artifact_name = "AgentConfiguration"
    codec_type = DianaAgentConfigCodec

    def proposal_instructions(self) -> str:
        return (
            "Return the complete agent configuration as JSON in <graph>. "
            "Keep name, version and every non-allowlisted field unchanged. "
            "Put all changes in the configuration; leave <prompt> empty. "
            + self.operator_description()
        )

    def validate_candidate(self, incumbent: dict, candidate: dict, mutation_policy: object) -> None:
        if mutation_policy != self.policy:
            raise ValueError("Mutation policy does not match the bound adapter")
        validate_configuration_candidate(incumbent, candidate, self.policy)


def validate_configuration_candidate(
    incumbent: dict,
    candidate: dict,
    policy: StructuredMutationPolicy,
) -> None:
    """Preserve native model/runtime bindings in addition to the explicit allowlist."""
    codec = DianaAgentConfigCodec()
    codec.validate(incumbent)
    codec.validate(candidate)
    if incumbent["name"] in {"pi", "deepseek_harness"}:
        mutable = {"system_prompt", "max_tokens", "reasoning"}
        for key in set(incumbent["config"]) | set(candidate["config"]):
            if key not in mutable and incumbent["config"].get(key) != candidate["config"].get(key):
                raise PermissionError("Native runtime and model bindings are immutable")
    validate_named_configuration(incumbent, candidate, policy)


__all__ = [
    "ConfigurationArtifactAdapter",
    "DianaAgentConfigCodec",
    "canonical_bytes",
    "reject_inline_secrets",
    "validate_configuration_candidate",
]

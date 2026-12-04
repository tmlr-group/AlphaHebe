"""Durable provider-neutral named configurations and bounded artifact mutation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import yaml
from alphacore.json_codec import canonical_json_bytes as canonical_bytes

from alphahebe.artifacts import (
    ArtifactMutation,
    ArtifactPayload,
    ArtifactVersion,
    PromptPatch,
    RolePromptTarget,
)
from alphahebe.artifacts.prompt.proposal import text_digest
from alphahebe.artifacts.structured import (
    BoundedStructuredConfigMaterializer,
    ConfigSelector,
    StructuredMutation,
    StructuredMutationPolicy,
    read_mapping_path,
    replace_mapping_path,
    structured_value_digest,
)
from alphahebe.runs import RunRepository


def reject_inline_secrets(value: object) -> None:
    """Credential injection belongs to execution, never to a candidate payload."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in {"api_key", "token", "password", "authorization", "secret"}:
                if item not in (None, ""):
                    raise ValueError("Do not persist credentials in candidate configuration")
            reject_inline_secrets(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_inline_secrets(item)


class ConfigurationCodec:
    """Serialize named configuration material without selecting an evaluation provider."""

    integration_id = "alphahebe.configuration"
    provider = "alphahebe"
    payload_schema = "alphahebe.configuration.v1"

    def load(self, source: object) -> dict:
        if isinstance(source, ArtifactPayload):
            if (source.provider, source.codec, source.codec_version) != (
                self.provider,
                self.integration_id,
                "1",
            ):
                raise ValueError("Unsupported agent configuration payload codec")
            value = json.loads(source.content)
        elif isinstance(source, (str, Path)):
            value = yaml.safe_load(Path(source).read_text())
        elif isinstance(source, Mapping):
            value = json.loads(canonical_bytes(dict(source)))
        else:
            raise TypeError("Expected configuration mapping, YAML/JSON path or artifact payload")
        self.validate(value)
        return value

    def validate(self, config: dict) -> None:
        if not isinstance(config, dict) or set(config) != {"name", "version", "config"}:
            raise ValueError("Agent material requires exactly name, version and config")
        if any(not isinstance(config[key], str) or not config[key] for key in ("name", "version")):
            raise ValueError("Agent name and version must be non-empty")
        if not isinstance(config["config"], dict):
            raise TypeError("agent config must be a mapping")
        canonical_bytes(config)
        reject_inline_secrets(config)

    def dump(self, config: dict) -> ArtifactPayload:
        self.validate(config)
        return ArtifactPayload(
            canonical_bytes(config),
            "workflow",
            self.provider,
            "application/json",
            self.payload_schema,
            self.integration_id,
            "1",
        )

    def read(self, config: dict, selector: ConfigSelector) -> object:
        return read_mapping_path(config, selector)

    def replace(self, config: dict, selector: ConfigSelector, value: object) -> dict:
        return replace_mapping_path(config, selector, value)


class ConfigurationArtifactAdapter:
    """Prompt and Workflow controller ports over one native configuration codec."""

    artifact_name = "Configuration"
    codec_type = ConfigurationCodec
    operator_name = "BoundedConfigurationEdit"

    def __init__(
        self,
        repository: RunRepository,
        run_id: str,
        *,
        policy: StructuredMutationPolicy,
        prompt_slots: Mapping[str, ConfigSelector] | None = None,
        method_id: str = "external-workflow",
    ) -> None:
        self.repository = repository
        self.run_id = run_id
        self.policy = policy
        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError("method_id must be non-empty")
        self.method_id = method_id
        self.prompt_slots = dict(prompt_slots or {})
        self.codec = self.codec_type()
        self.materializer = BoundedStructuredConfigMaterializer(self.codec)
        if any(selector.path[0] != "config" for selector in policy.allowed_selectors):
            raise ValueError("Agent identity is immutable; only explicit config slots may change")
        if not set(self.prompt_slots.values()) <= policy.allowed_selectors:
            raise ValueError("Prompt slots must be allowlisted")

    def _commit(
        self,
        config: dict,
        parent: ArtifactVersion | None,
        label: str,
        *,
        method_id: str | None = None,
        parent_version_ids: tuple[str, ...] | None = None,
        mutation_record: dict | None = None,
    ) -> ArtifactVersion:
        parents = (
            tuple(parent_version_ids)
            if parent_version_ids is not None
            else ((parent.version_id,) if parent else ())
        )
        if parent is not None and (not parents or parents[0] != parent.version_id):
            raise ValueError("Registration must retain its primary search parent")
        if mutation_record is not None and {"kind", "changes", "digest"}.intersection(
            mutation_record
        ):
            raise ValueError("Candidate metadata cannot override artifact mutation identity")
        payload = self.codec.dump(config)
        mutation = {"kind": "configuration", "digest": self.candidate_digest(config)}
        if parent is not None:
            before = self.read_config(parent)
            mutation["changes"] = [
                {
                    "path": list(selector.path),
                    "before_digest": structured_value_digest(self.codec.read(before, selector)),
                    "after_digest": structured_value_digest(self.codec.read(config, selector)),
                }
                for selector in sorted(self.policy.allowed_selectors, key=repr)
                if self.codec.read(before, selector) != self.codec.read(config, selector)
            ]
        if mutation_record is not None:
            mutation.update(mutation_record)
        attempt = self.repository.record_attempt(
            run_id=self.run_id,
            method_id=(method_id or self.method_id) if parent else "baseline",
            status="proposed",
            parent_version_ids=parents,
            proposal=mutation,
            method_candidate_id=label,
            idempotency_key=f"{label}:attempt",
        )
        return self.repository.commit_artifact(
            run_id=self.run_id,
            attempt_id=attempt.attempt_id,
            payload=payload,
            parent_version_ids=parents,
            mutation=mutation,
            idempotency_key=f"{label}:version",
        )

    def register_workflow(self, parent, candidate, candidate_id, *, parent_version_ids, mutation):
        """Publish a proposed version before evaluation, retaining all search parents."""
        self.validate_candidate(self.read_config(parent), candidate, self.policy)
        return self._commit(
            candidate,
            parent,
            candidate_id,
            parent_version_ids=parent_version_ids,
            mutation_record=mutation,
        )

    def seed(self, source: object) -> ArtifactVersion:
        return self._commit(self.codec.load(source), None, "baseline")

    def read_config(self, version: ArtifactVersion) -> dict:
        stored = self.repository.get_version(version.version_id)
        if stored != version or stored.run_id != self.run_id:
            raise ValueError("Artifact version does not belong to this run")
        return self.codec.load(self.repository.load_payload(version.version_id))

    def candidate_digest(self, candidate: dict) -> str:
        return hashlib.sha256(self.codec.dump(candidate).content).hexdigest()

    def validate_artifact(self, candidate: dict) -> None:
        self.codec.validate(candidate)

    def artifact_digest(self, candidate: dict) -> str:
        return self.candidate_digest(candidate)

    def serialize_artifact(self, candidate: dict) -> str:
        return self.codec.dump(candidate).content.decode()

    def deserialize_artifact(self, serialized: str) -> dict:
        candidate = json.loads(serialized)
        self.codec.validate(candidate)
        return candidate

    def parse_artifact(self, parent: dict, serialized: str) -> tuple[dict, ArtifactMutation]:
        """Validate a complete serialized proposal before it can reach execution."""
        candidate = self.deserialize_artifact(serialized)
        self.validate_candidate(parent, candidate, self.policy)
        changed = [
            selector
            for selector in sorted(self.policy.allowed_selectors, key=repr)
            if self.codec.read(parent, selector) != self.codec.read(candidate, selector)
        ]
        if not changed:
            raise ValueError(
                "Candidate configuration must differ from its parent: change an allowlisted "
                "value. Formatting or numerically equal values do not count as a change"
            )
        return candidate, ArtifactMutation(
            kind="configuration",
            paths=tuple(json.dumps(list(selector.path)) for selector in changed),
        )

    def operator_description(self) -> str:
        paths = [list(item.path) for item in sorted(self.policy.allowed_selectors, key=repr)]
        return f"Edit only these allowlisted configuration paths: {json.dumps(paths)}."

    def mutation_instructions(self) -> str:
        """Describe the bound mutation scope independently of proposer wire format."""
        return (
            "Keep name, version and every non-allowlisted field unchanged. "
            + self.operator_description()
        )

    def proposal_instructions(self) -> str:
        return (
            "Return the complete named configuration as JSON in <graph>. "
            "Put all changes in the configuration; leave <prompt> empty. "
            + self.mutation_instructions()
        )

    def validate_candidate(self, incumbent: dict, candidate: dict, mutation_policy: object) -> None:
        if mutation_policy != self.policy:
            raise ValueError("Mutation policy does not match the bound adapter")
        validate_configuration_candidate(incumbent, candidate, self.policy)

    def materialize_workflow(self, parent: ArtifactVersion, candidate: dict, candidate_id: str):
        self.validate_candidate(self.read_config(parent), candidate, self.policy)
        return self._commit(candidate, parent, candidate_id)

    def read_prompt(self, version: ArtifactVersion, target: RolePromptTarget) -> str:
        selector = self.prompt_slots[target.role_id]
        text = self.codec.read(self.read_config(version), selector)
        if not isinstance(text, str):
            raise TypeError("Prompt slot must contain text")
        return text

    def materialize(self, parent: ArtifactVersion, patch: PromptPatch, candidate_id: str):
        before = self.read_prompt(parent, patch.target)
        if text_digest(before) != patch.before_digest:
            raise ValueError("Prompt patch has a stale preimage")
        config = self.read_config(parent)
        candidate = self.materializer.materialize(
            config,
            StructuredMutation(
                self.prompt_slots[patch.target.role_id],
                structured_value_digest(before),
                patch.after_text,
            ),
            self.policy,
        )
        self.validate_candidate(config, candidate, self.policy)
        return self._commit(candidate, parent, candidate_id, method_id=patch.method_id)


def validate_configuration_candidate(
    incumbent: dict,
    candidate: dict,
    policy: StructuredMutationPolicy,
) -> None:
    """Prove the candidate can be reconstructed solely from allowlisted slots."""
    codec = ConfigurationCodec()
    codec.validate(incumbent)
    codec.validate(candidate)
    projected = incumbent
    for selector in policy.allowed_selectors:
        if selector.path[0] != "config":
            raise ValueError("Agent identity is immutable")
        projected = codec.replace(projected, selector, codec.read(candidate, selector))
    if projected != candidate:
        allowed = [list(item.path) for item in sorted(policy.allowed_selectors, key=repr)]
        forbidden = _changed_json_paths(projected, candidate)
        raise PermissionError(
            "Candidate changed fields outside its mutation allowlist. "
            f"Allowed JSON paths: {json.dumps(allowed)}. "
            f"Forbidden changed JSON paths: {json.dumps(forbidden)}. "
            "Keep name, version and every non-allowlisted field unchanged; "
            "revise only the allowed paths relative to the same parent."
        )


def _changed_json_paths(before, after, path=()):
    """Describe differences between already-visible candidate files, without values."""
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        changed = []
        for key in sorted(before.keys() | after.keys()):
            child = (*path, key)
            if key not in before or key not in after:
                changed.append(list(child))
            else:
                changed.extend(_changed_json_paths(before[key], after[key], child))
        return changed
    if isinstance(before, list) and isinstance(after, list):
        changed = []
        for index in range(max(len(before), len(after))):
            child = (*path, index)
            if index >= len(before) or index >= len(after):
                changed.append(list(child))
            else:
                changed.extend(_changed_json_paths(before[index], after[index], child))
        return changed
    return [list(path)]

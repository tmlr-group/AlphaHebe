from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from alphahebe import (
    ArtifactPayload,
    BoundedStructuredConfigMaterializer,
    ConfigSelector,
    RunRepository,
    StructuredMutation,
    StructuredMutationPolicy,
    structured_value_digest,
)
from alphahebe.integrations.structured import read_mapping_path, replace_mapping_path


class _JsonFileCodec:
    integration_id = "fixture.json-file"

    def load(self, source: object) -> dict[str, object]:
        if isinstance(source, Path):
            raw = json.loads(source.read_text(encoding="utf-8"))
        elif isinstance(source, ArtifactPayload):
            if source.codec != "fixture-json" or source.codec_version != "1":
                raise ValueError("unsupported fixture JSON codec")
            raw = json.loads(source.content)
        elif isinstance(source, dict):
            raw = json.loads(json.dumps(source))
        else:
            raise TypeError("source must be a path, payload, or mapping")
        return raw

    def dump(self, config: dict[str, object]) -> ArtifactPayload:
        return ArtifactPayload(
            content=json.dumps(config, sort_keys=True, separators=(",", ":")).encode(),
            artifact_kind="workflow",
            provider="fixture",
            media_type="application/json",
            schema_version="fixture.config.v1",
            codec="fixture-json",
            codec_version="1",
        )

    @staticmethod
    def read(config: dict[str, object], selector: ConfigSelector) -> object:
        return read_mapping_path(config, selector)

    @staticmethod
    def replace(
        config: dict[str, object], selector: ConfigSelector, value: object
    ) -> dict[str, object]:
        return replace_mapping_path(config, selector, value)

    @staticmethod
    def validate(config: dict[str, object]) -> None:
        if set(config) != {"agent", "budget"}:
            raise ValueError("unknown fixture config keys")
        if not isinstance(config["agent"], dict):
            raise TypeError("agent must be a mapping")
        if not isinstance(config["budget"], int) or config["budget"] <= 0:
            raise ValueError("budget must be positive")


@dataclass(frozen=True, slots=True)
class _TypedConfig:
    prompt: str
    budget: int


class _TypedCodec:
    integration_id = "fixture.typed"

    def load(self, source: object) -> _TypedConfig:
        if isinstance(source, _TypedConfig):
            config = source
        elif isinstance(source, ArtifactPayload):
            if source.codec != "fixture-typed-json" or source.codec_version != "1":
                raise ValueError("unsupported fixture typed codec")
            config = _TypedConfig(**json.loads(source.content))
        else:
            raise TypeError("source must be a typed config or payload")
        return config

    def dump(self, config: _TypedConfig) -> ArtifactPayload:
        return ArtifactPayload(
            content=json.dumps(
                {"budget": config.budget, "prompt": config.prompt},
                sort_keys=True,
                separators=(",", ":"),
            ).encode(),
            artifact_kind="prompt",
            provider="typed-fixture",
            media_type="application/json",
            schema_version="fixture.typed.v1",
            codec="fixture-typed-json",
            codec_version="1",
        )

    @staticmethod
    def read(config: _TypedConfig, selector: ConfigSelector) -> object:
        if selector.path not in {("prompt",), ("budget",)}:
            raise KeyError(selector.label)
        return getattr(config, selector.path[0])

    @staticmethod
    def replace(config: _TypedConfig, selector: ConfigSelector, value: object) -> _TypedConfig:
        if selector.path == ("prompt",):
            if not isinstance(value, str):
                raise TypeError("prompt must be a string")
            return replace(config, prompt=value)
        if selector.path == ("budget",):
            if not isinstance(value, int):
                raise TypeError("budget must be an integer")
            return replace(config, budget=value)
        raise KeyError(selector.label)

    @staticmethod
    def validate(config: _TypedConfig) -> None:
        if not config.prompt.strip():
            raise ValueError("prompt must be non-empty")
        if config.budget <= 0:
            raise ValueError("budget must be positive")


def _commit(
    repository: RunRepository,
    materializer,
    candidate,
    *,
    run_id: str,
):  # noqa: ANN001, ANN202
    repository.create_run(run_id, {"integration": materializer.integration_id})
    attempt = repository.record_attempt(
        run_id=run_id,
        method_id="fixture",
        status="materialized",
        idempotency_key="attempt",
    )
    return repository.commit_artifact(
        run_id=run_id,
        attempt_id=attempt.attempt_id,
        payload=materializer.dump(candidate),
        idempotency_key="version",
    )


def test_serialized_config_mutates_allowlisted_key_and_rehydrates(tmp_path: Path) -> None:
    source = tmp_path / "harness.json"
    source.write_text(
        json.dumps({"agent": {"prompt": "seed", "tool": "search"}, "budget": 3}),
        encoding="utf-8",
    )
    selector = ConfigSelector(("agent", "prompt"))
    materializer = BoundedStructuredConfigMaterializer(_JsonFileCodec())
    parent = materializer.load(source)
    candidate = materializer.materialize(
        parent,
        StructuredMutation(selector, structured_value_digest("seed"), "improved"),
        StructuredMutationPolicy(frozenset({selector})),
    )
    repository = RunRepository(tmp_path / "history")
    version = _commit(repository, materializer, candidate, run_id="json-run")

    restored = BoundedStructuredConfigMaterializer(_JsonFileCodec()).load(
        RunRepository(repository.root).load_payload(version.version_id)
    )

    assert restored == {"agent": {"prompt": "improved", "tool": "search"}, "budget": 3}
    assert json.loads(source.read_text(encoding="utf-8"))["agent"]["prompt"] == "seed"


def test_structured_mutation_rejects_stale_or_unauthorized_selector(tmp_path: Path) -> None:
    materializer = BoundedStructuredConfigMaterializer(_JsonFileCodec())
    parent = materializer.load({"agent": {"prompt": "seed"}, "budget": 3})
    prompt = ConfigSelector(("agent", "prompt"))
    budget = ConfigSelector(("budget",))
    policy = StructuredMutationPolicy(frozenset({prompt}))

    with pytest.raises(ValueError, match="stale"):
        materializer.materialize(
            parent,
            StructuredMutation(prompt, structured_value_digest("other"), "candidate"),
            policy,
        )
    with pytest.raises(PermissionError, match="not mutable"):
        materializer.materialize(
            parent,
            StructuredMutation(budget, structured_value_digest(3), 99),
            policy,
        )


def test_typed_config_mutates_native_field_and_rehydrates(tmp_path: Path) -> None:
    selector = ConfigSelector(("prompt",))
    materializer = BoundedStructuredConfigMaterializer(_TypedCodec())
    parent = materializer.load(_TypedConfig(prompt="seed", budget=4))
    candidate = materializer.materialize(
        parent,
        StructuredMutation(selector, structured_value_digest("seed"), "typed candidate"),
        StructuredMutationPolicy(frozenset({selector})),
    )
    repository = RunRepository(tmp_path / "history")
    version = _commit(repository, materializer, candidate, run_id="typed-run")

    restored = BoundedStructuredConfigMaterializer(_TypedCodec()).load(
        RunRepository(repository.root).load_payload(version.version_id)
    )

    assert restored == _TypedConfig(prompt="typed candidate", budget=4)
    assert parent == _TypedConfig(prompt="seed", budget=4)


def test_constructed_invalid_config_remains_a_rehydratable_version(tmp_path: Path) -> None:
    selector = ConfigSelector(("budget",))
    materializer = BoundedStructuredConfigMaterializer(_JsonFileCodec())
    parent = materializer.load({"agent": {"prompt": "seed"}, "budget": 3})
    candidate = materializer.materialize(
        parent,
        StructuredMutation(selector, structured_value_digest(3), -1),
        StructuredMutationPolicy(frozenset({selector})),
    )
    repository = RunRepository(tmp_path / "history")
    version = _commit(repository, materializer, candidate, run_id="invalid-run")

    with pytest.raises(ValueError, match="budget must be positive"):
        materializer.validate(candidate)

    restored = materializer.load(repository.load_payload(version.version_id))
    assert restored["budget"] == -1
    assert repository.get_version(version.version_id) == version

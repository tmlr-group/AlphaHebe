from __future__ import annotations

from alphahebe import ArtifactPayload, HarnessIntegration


class _Materializer:
    integration_id = "fixture"

    def load(self, source: object) -> dict[str, str]:
        assert isinstance(source, dict)
        return dict(source)

    def project(self, config: dict[str, str]) -> object:
        return config["prompt"]

    def materialize(
        self,
        parent: dict[str, str],
        proposal: str,
        policy: object,
    ) -> dict[str, str]:
        assert policy == {"prompt"}
        return {**parent, "prompt": proposal}

    def validate(self, config: dict[str, str]) -> None:
        if not config["prompt"].strip():
            raise ValueError("prompt must be non-empty")

    def dump(self, config: dict[str, str]) -> ArtifactPayload:
        return ArtifactPayload(
            content=config["prompt"].encode(),
            artifact_kind="prompt",
            provider="fixture",
            media_type="text/plain",
            schema_version="fixture.v1",
            codec="utf8",
            codec_version="1",
        )


class _Executor:
    def execute(self, payload: ArtifactPayload, envelope: object) -> str:
        assert envelope == {"task": "fixture"}
        return payload.content.decode()


def test_harness_integration_composes_native_capabilities() -> None:
    integration = HarnessIntegration(_Materializer(), _Executor())
    parent = integration.materializer.load({"prompt": "seed"})
    candidate = integration.materializer.materialize(parent, "improved", {"prompt"})
    integration.materializer.validate(candidate)
    payload = integration.materializer.dump(candidate)

    assert integration.executor.execute(payload, {"task": "fixture"}) == "improved"

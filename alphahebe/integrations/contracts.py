"""Provider-neutral contracts implemented by target-system integrations."""

from __future__ import annotations

from typing import Generic, Protocol, TypeVar

from alphahebe.artifacts import ArtifactPayload

NativeConfigT = TypeVar("NativeConfigT")
ProposalT = TypeVar("ProposalT")
ExecutionResultT = TypeVar("ExecutionResultT")


class StructuredConfigMaterializer(Protocol[NativeConfigT, ProposalT]):
    """Load and mutate a target-native configuration without defining its schema."""

    @property
    def integration_id(self) -> str: ...

    def load(self, source: object) -> NativeConfigT: ...

    def project(self, config: NativeConfigT) -> object: ...

    def materialize(
        self,
        parent: NativeConfigT,
        proposal: ProposalT,
        policy: object,
    ) -> NativeConfigT: ...

    def validate(self, config: NativeConfigT) -> None: ...

    def dump(self, config: NativeConfigT) -> ArtifactPayload: ...


class ArtifactExecutor(Protocol[ExecutionResultT]):
    """Execute a committed target-native payload under an immutable envelope."""

    def execute(self, payload: ArtifactPayload, envelope: object) -> ExecutionResultT: ...


class HarnessIntegration(Generic[NativeConfigT, ProposalT, ExecutionResultT]):
    """Small facade composing target-owned materialization and execution."""

    def __init__(
        self,
        materializer: StructuredConfigMaterializer[NativeConfigT, ProposalT],
        executor: ArtifactExecutor[ExecutionResultT],
    ) -> None:
        self.materializer = materializer
        self.executor = executor


__all__ = [
    "ArtifactExecutor",
    "HarnessIntegration",
    "StructuredConfigMaterializer",
]

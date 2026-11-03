"""Hebe ownership policy for the shared bounded container mechanism."""

from alphacore.containers import (
    ContainerOwnership,
    ContainerProgramConfig,
    ContainerProgramResult,
    ContainerRuntimeError,
    resolve_image,
)
from alphacore.containers import (
    DockerPythonRunner as _DockerPythonRunner,
)

OWNERSHIP = ContainerOwnership(
    namespace="hebe",
    label="org.alphahebe.container-owner",
    identity_schema="alphahebe.container-python.v1",
)


class DockerPythonRunner(_DockerPythonRunner):
    """Preserve the persisted Hebe owner namespace and container protocol."""

    def __init__(self, config: ContainerProgramConfig):
        super().__init__(config, ownership=OWNERSHIP)


__all__ = [
    "ContainerProgramConfig",
    "ContainerProgramResult",
    "ContainerRuntimeError",
    "DockerPythonRunner",
    "resolve_image",
]

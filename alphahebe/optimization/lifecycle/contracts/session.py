"""Provider-neutral session and bounded tool contracts, not an optimization loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphahebe.optimization.skills import SkillBundle


class OptimizerSessionInterrupted(RuntimeError):
    """A runtime-confirmed transient interruption, not an invalid tool result."""


@dataclass(frozen=True)
class OptimizerTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]] = field(repr=False)
    # Pi can check the original JSON before its SDK's optional coercion.
    strict_arguments: bool = False

    def __post_init__(self) -> None:
        if type(self.strict_arguments) is not bool:
            raise ValueError("strict_arguments must be a boolean")


@dataclass(frozen=True)
class OptimizerSessionResult:
    text: str
    usage: dict[str, Any]
    events: tuple[dict[str, Any], ...]
    identity: dict[str, Any]


class OptimizerSession(Protocol):
    @property
    def identity(self) -> Mapping[str, Any]: ...

    def run(
        self,
        prompt: str,
        *,
        system_prompt: str,
        skills: Sequence[SkillBundle],
        tools: Sequence[OptimizerTool],
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> OptimizerSessionResult: ...


class CheckpointedOptimizerSession(OptimizerSession, Protocol):
    """Optional runtime capability; controller storage stays provider-neutral.

    ``checkpoint`` is private runtime state bound to the same session identity.
    A runtime must synchronously call ``on_checkpoint`` before tool dispatch
    and before acknowledging its result. It must not save credentials or load
    ambient project context. In-flight model requests may be repeated; committed
    controller effects are recovered through their independent tool receipts.
    """

    def run_durable(
        self,
        prompt: str,
        *,
        system_prompt: str,
        skills: Sequence[SkillBundle],
        tools: Sequence[OptimizerTool],
        checkpoint: dict[str, Any] | None,
        on_checkpoint: Callable[[dict[str, Any]], None],
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> OptimizerSessionResult: ...

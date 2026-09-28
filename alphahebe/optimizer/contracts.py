"""Provider-neutral session and bounded tool contracts, not an optimization loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from alphahebe.skills import SkillBundle


@dataclass(frozen=True)
class OptimizerTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]] = field(repr=False)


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

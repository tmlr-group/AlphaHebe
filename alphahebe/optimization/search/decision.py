"""Provider-neutral runtime transport contract for one bounded decision turn."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


class ImproverRuntime(Protocol):
    """One improver session: consumes instructions, drives tools, returns a decision."""

    def run_turn(
        self, instructions: str, tools: ToolClient, context: Mapping[str, object]
    ) -> TurnResult: ...


class ToolClient(Protocol):
    """The transport the runtime uses to reach the tool backend."""

    def call(self, name: str, arguments: Mapping[str, object]) -> object: ...


@dataclass(frozen=True)
class TurnResult:
    final_text: str

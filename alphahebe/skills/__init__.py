"""Packaged method instructions for optimizer agents, not developer skills."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files

from .catalog import CATALOG

SKILL_NAMES = ("diagnose", "optimize", "model-training", "dependency-feedback", *CATALOG)


@dataclass(frozen=True)
class SkillBundle:
    """Exact instructions loaded into an optimizer session and their provenance."""

    name: str
    instructions: str
    sha256: str


def load_skill(name: str) -> SkillBundle:
    """Load a supported, self-contained runtime Skill from the installed package.

    The digest covers exactly the UTF-8 instructions returned here. Skills do not
    depend on workstation-specific developer instructions or unrecorded resources.
    """
    if name not in SKILL_NAMES:
        raise ValueError(f"Unknown optimizer skill {name!r}; choose from {SKILL_NAMES}")
    instructions = files(__package__).joinpath(name, "SKILL.md").read_text(encoding="utf-8")
    return SkillBundle(
        name=name,
        instructions=instructions,
        sha256=sha256(instructions.encode("utf-8")).hexdigest(),
    )


__all__ = ["SKILL_NAMES", "SkillBundle", "load_skill"]

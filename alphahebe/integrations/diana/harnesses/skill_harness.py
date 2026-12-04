"""Skill text is mutable; the solver's base prompt and runtime remain fixed."""

from __future__ import annotations

import hashlib

from alphadiana.harness.registry import register_agent

from alphahebe.artifacts.skill import validate_skill
from alphahebe.integrations.diana.harnesses.prompt_harness import (
    PackagedPromptAgent,
    _native_prompt,
)

AGENT_NAME = "hebe_skill_harness"


def package_skill(agent, skill, *, edit_route="vanilla"):
    return {
        "name": AGENT_NAME,
        "version": agent["version"],
        "config": {
            "target": agent["name"],
            "settings": agent["config"],
            "skill": validate_skill(skill),
            "edit_route": edit_route,
        },
    }


@register_agent(AGENT_NAME)
class PackagedSkillAgent(PackagedPromptAgent):
    """Load the selected skill through the existing trusted prompt-overlay renderer."""

    name = AGENT_NAME

    def setup(self, config):
        if set(config) - {"target", "settings", "skill", "api_key", "_execution_id", "edit_route"}:
            raise ValueError("Unsupported skill harness configuration")
        skill = validate_skill(config["skill"])
        if config.get("edit_route", "vanilla") not in {"vanilla", "candidate_ts"}:
            raise ValueError("Unknown skill edit route")
        text = "# Skill: " + skill["name"] + "\n\n" + skill["instructions"]
        material = {key: value for key, value in config.items() if key != "skill"}
        material.update(
            prompt=text,
            package_sha256=hashlib.sha256(
                _native_prompt(config["target"], text).encode("utf-8")
            ).hexdigest(),
        )
        super().setup(material)

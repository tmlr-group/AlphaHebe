"""Bounded skill instructions, independent of any solver or evaluator provider."""


def validate_skill(skill):
    if not isinstance(skill, dict) or set(skill) != {"name", "instructions"}:
        raise ValueError("Skill requires exactly name and instructions")
    if not isinstance(skill["name"], str) or not skill["name"].strip():
        raise ValueError("Skill name must be nonempty text")
    text = skill["instructions"]
    if not isinstance(text, str) or "\0" in text or len(text.encode("utf-8")) > 65536:
        raise ValueError("Skill instructions require bounded UTF-8 text")
    return skill

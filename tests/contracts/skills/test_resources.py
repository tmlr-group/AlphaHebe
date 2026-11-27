"""Runtime Skills resolve from installed package resources with exact provenance."""

from __future__ import annotations

from hashlib import sha256
from importlib.resources import files

import pytest
import yaml

from alphahebe.optimization.skills import SKILL_NAMES, load_skill


@pytest.mark.parametrize("name", SKILL_NAMES)
def test_skill_bundle_contains_exact_packaged_instructions(name: str) -> None:
    bundle = load_skill(name)
    source = (
        files("alphahebe.optimization.skills")
        .joinpath(name, "SKILL.md")
        .read_text(encoding="utf-8")
    )

    assert bundle.name == name
    assert bundle.instructions == source
    assert bundle.sha256 == sha256(source.encode("utf-8")).hexdigest()
    _, frontmatter, body = source.split("---", 2)
    metadata = yaml.safe_load(frontmatter)
    assert metadata["name"] == name
    assert metadata["description"].strip()
    assert body.strip()


@pytest.mark.parametrize("name", ["", "GEPA", "../gepa", "../../AGENTS.md", "run-gepa"])
def test_unregistered_paths_cannot_be_loaded_as_skills(name: str) -> None:
    with pytest.raises(ValueError, match="Unknown optimizer skill"):
        load_skill(name)


def test_all_packaged_skill_entrypoints_are_registered() -> None:
    def entries(root, prefix=""):
        for resource in root.iterdir():
            if not resource.is_dir():
                continue
            name = prefix + resource.name
            if resource.joinpath("SKILL.md").is_file():
                yield name
            yield from entries(resource, name + "/")

    assert set(entries(files("alphahebe.optimization.skills"))) == set(SKILL_NAMES)

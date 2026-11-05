"""The complete source-distribution migration retains discoverable inputs and contracts."""

import ast
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_relocation_map_resolves_every_source_and_removes_abandoned_paths():
    manifest = json.loads((ROOT / "docs/migrations/repository-layout.json").read_text())
    assert manifest["schema"] == "alphahebe.repository-layout-migration.v1"
    destinations = list(manifest["moves"].values())
    assert len(destinations) == len(set(destinations))
    for old, new in manifest["moves"].items():
        assert not (ROOT / old).exists(), old
        assert (ROOT / new).is_file(), new
    assert not (ROOT / "alphahebe/improver/fixtures.py").exists()
    assert (ROOT / "examples/workflows/fixtures.py").is_file()


def test_legacy_owners_contain_only_the_explicit_public_compatibility_surface():
    manifest = json.loads((ROOT / "docs/migrations/repository-layout.json").read_text())
    retained = {entry["path"] for entry in manifest["retained_compatibility"]}
    for owner in ("methods", "pipeline", "improver"):
        for path in (ROOT / "alphahebe" / owner).rglob("*.py"):
            assert path.relative_to(ROOT).as_posix() in retained
            tree = ast.parse(path.read_text())
            definitions = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
            assert not definitions, path
            functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
            assert not functions or (path.name == "__main__.py" and len(functions) == 1)


@pytest.mark.parametrize("name,platform", [("mac", "darwin"), ("linux", "linux")])
def test_acceptance_manifests_name_existing_checks_without_enabling_live_profiles(name, platform):
    profile = yaml.safe_load((ROOT / "configs/acceptance" / f"{name}.yaml").read_text())
    assert profile["schema"] == "alphahebe.acceptance-profile.v1"
    assert profile["platform"] == platform
    assert profile["prerequisites"] and profile["real_runtime_requires_separate_authorization"]
    for command in profile["checks"]:
        assert command[0] in {"python", "ruff"}
        for argument in command:
            if argument.startswith("tests/"):
                assert (ROOT / argument).exists(), argument

"""The complete source-distribution migration retains discoverable inputs and contracts."""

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
    retired_files = set(manifest["retired_destination_files"])
    assert retired_files <= set(destinations)
    for path in retired_files:
        assert not (ROOT / path).exists(), path
    retired_trees = tuple(map(Path, manifest["retired_destination_trees"]))
    for tree in retired_trees:
        assert any(Path(destination).is_relative_to(tree) for destination in destinations), tree
        assert not (ROOT / tree).exists(), tree
    for old, new in manifest["moves"].items():
        assert not (ROOT / old).exists(), old
        if new not in retired_files and not any(
            Path(new).is_relative_to(tree) for tree in retired_trees
        ):
            assert (ROOT / new).is_file(), new
    assert not (ROOT / "alphahebe/improver/fixtures.py").exists()
    assert (ROOT / "tests/fixtures/legacy_examples/workflows/fixtures.py").is_file()


def test_removed_owners_are_not_present_or_aliased():
    import importlib
    import sys

    retired = (
        "methods",
        "pipeline",
        "improver",
        "integrations.classification_experiment",
        "integrations.pi.recovery_migration",
        "integrations.verl",
        "integrations.megatron",
        "search.model.selection",
        "integrations.structured",
        "optimization.control",
        "optimization.search",
        "optimization.optimizer",
    )
    for owner in retired:
        path = ROOT / "alphahebe" / owner.replace(".", "/")
        assert not path.exists() and not path.with_suffix(".py").exists()
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("alphahebe." + owner)
        assert "alphahebe." + owner not in sys.modules


@pytest.mark.parametrize("name,platform", [("mac", "darwin"), ("linux", "linux")])
def test_acceptance_manifests_name_existing_checks_without_enabling_live_profiles(name, platform):
    profile = yaml.safe_load((ROOT / "tests/profiles" / f"{name}.yaml").read_text())
    assert profile["schema"] == "alphahebe.acceptance-profile.v1"
    assert profile["platform"] == platform
    assert profile["prerequisites"] and profile["real_runtime_requires_separate_authorization"]
    for command in profile["checks"]:
        assert command[0] in {"python", "ruff"}
        for argument in command:
            if argument.startswith("tests/"):
                assert (ROOT / argument).exists(), argument


def test_every_retired_module_has_a_resolvable_documented_canonical_owner():
    migration = json.loads((ROOT / "docs/migrations/canonical-only-0.2.json").read_text())
    for old, new in migration["modules"].items():
        retired = ROOT / old.replace(".", "/")
        canonical = ROOT / new.replace(".", "/")
        assert not retired.with_suffix(".py").exists() and not retired.exists(), old
        assert canonical.with_suffix(".py").is_file() or (canonical / "__init__.py").is_file(), new

"""Current source owners, test inputs and acceptance profiles remain discoverable."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_test_groups_and_shared_inputs_are_discoverable():
    for group in ("unit", "contracts", "integration"):
        assert any((ROOT / "tests" / group).rglob("test_*.py")), group
    for fixture in (
        "legacy_examples/workflows/fixtures.py",
        "native_harness.py",
        "tiny_checkpoint.py",
    ):
        assert (ROOT / "tests/fixtures" / fixture).is_file(), fixture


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
        "optimization.methods.agent.gepa",
        "artifacts.tool",
        "backends.megatron.converters.mapping_cli",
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


def test_current_implementation_owners_are_real_packages():
    for owner in (
        "artifacts",
        "backends/verl",
        "backends/megatron",
        "integrations/diana",
        "optimization/lifecycle/contracts",
        "optimization/lifecycle/proposal",
        "optimization/lifecycle/evaluation",
        "optimization/lifecycle/selection",
        "optimization/methods/agent",
        "optimization/methods/text",
        "optimization/methods/model",
        "runs",
        "workflows/fixed",
    ):
        assert (ROOT / "alphahebe" / owner / "__init__.py").is_file(), owner

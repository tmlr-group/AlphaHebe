"""Keep AlphaHebe package ownership independent and discoverable."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).parents[2]
_ALPHAHEBE_ROOT = _REPOSITORY_ROOT / "alphahebe"


def test_core_and_source_runtime_import_without_target_projects():
    script = """
import importlib
import importlib.abc
import sys
class RejectTargets(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'alphadiana', 'alphaapollo', 'mmsearch', 'engine', 'services',
            'torch', 'ray', 'verl', 'megatron'
        }:
            raise AssertionError('Target project imported: ' + fullname)
sys.meta_path.insert(0, RejectTargets())
for group in (
    "runtime", "harnesses", "optimization", "models", "training", "serving", "benchmarks"
):
    importlib.import_module("alphahebe.integrations.diana." + group)
import alphahebe.integrations.apollo.training
from alphahebe.optimization.lifecycle import WorkflowOptimizationController
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner
from alphahebe.integrations.bindings.prompt_workflow import PromptWorkflowAdapter
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.backends.verl.on_policy.hf_training import run_hf_training
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=_REPOSITORY_ROOT)


def test_diana_root_contains_only_its_python_package_entrypoint():
    root = _ALPHAHEBE_ROOT / "integrations" / "diana"
    assert {path.name for path in root.glob("*.py")} == {"__init__.py"}


def test_optional_training_engine_is_not_an_embedded_source_submodule() -> None:
    assert not (_REPOSITORY_ROOT / ".gitmodules").exists()
    assert not (_REPOSITORY_ROOT / "third_party" / "verl").exists()


def _imported_modules(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    return tuple(modules)


def test_apollo_imports_are_confined_to_the_explicit_trajectory_adapter() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*.py")
        if any(
            module == "alphaapollo" or module.startswith("alphaapollo.")
            for module in _imported_modules(path)
        )
    ]

    assert violations == ["integrations/apollo/training.py"]


def test_lifecycle_does_not_import_text_methods_or_agent_drivers() -> None:
    search_root = _ALPHAHEBE_ROOT / "optimization" / "lifecycle"
    assert search_root.is_dir()
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in search_root.rglob("*.py")
        if any(
            module.startswith(
                (
                    "alphahebe.optimization.methods.text",
                    "alphahebe.optimization.methods.agent",
                    "alphahebe.workflows.",
                )
            )
            for module in _imported_modules(path)
        )
    ]

    assert violations == []


def test_artifacts_do_not_import_lifecycle_or_integrations() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in (_ALPHAHEBE_ROOT / "artifacts").rglob("*.py")
        if any(
            module.startswith(("alphahebe.optimization.lifecycle", "alphahebe.integrations"))
            for module in _imported_modules(path)
        )
    ]
    assert violations == []


def test_composition_does_not_import_private_run_storage() -> None:
    composition_roots = tuple(_ALPHAHEBE_ROOT / name for name in ("workflows",))
    violations = [
        str(path.relative_to(_REPOSITORY_ROOT))
        for path in [
            *(p for root in composition_roots for p in root.rglob("*.py")),
            _ALPHAHEBE_ROOT / "api.py",
        ]
        if any(
            module == "alphahebe.runs._storage" or module.startswith("alphahebe.runs._storage.")
            for module in _imported_modules(path)
        )
    ]

    assert violations == []


def test_removed_ambiguous_modules_do_not_return() -> None:
    removed = (
        "_immutable.py",
        "integration.py",
        "lifecycle.py",
        "repository.py",
        "runs.py",
        "source.py",
        "structured.py",
        "_repository",
        "control/history.py",
        "optimization/control",
        "optimization/search",
        "optimization/optimizer",
        "integrations/apollo/on_policy",
        "integrations/apollo/adapters",
        "integrations/apollo/rollout_contract.py",
        "integrations/codex_loopback.py",
        "integrations/diana/namespace_program.py",
        "integrations/diana/service_source.py",
        "integrations/diana/skydiscover_tasks.py",
        "integrations/diana/training/collector.py",
        "integrations/harness_hooks.py",
        "integrations/improver_pi/extension_template.ts",
        "integrations/improver_pi/runner.py",
        "integrations/mock_harness_provider.py",
        "backends/verl/native_training.py",
        "backends/verl/configs/native",
    )

    assert [path for value in removed if (path := _ALPHAHEBE_ROOT / value).exists()] == []


def test_alphahebe_does_not_name_target_native_types_or_combined_modules() -> None:
    native_type_violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*.py")
        if "RunConfig" in path.read_text(encoding="utf-8")
    ]
    combined_names = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*")
        if "alphahebe_alphaapollo" in path.name or "alphaloop_alphaapollo" in path.name
    ]

    assert native_type_violations == []
    assert combined_names == []


def test_experiments_keeps_training_imports_lazy() -> None:
    """Ordinary evaluation must not require the optional training backend."""
    experiments_root = _ALPHAHEBE_ROOT / "workflows" / "baselines"
    violations = []
    for path in experiments_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            imported: list[str] = []
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
            if any(
                module == "alphahebe.backends.verl" or module.startswith("alphahebe.backends.verl.")
                for module in imported
            ):
                violations.append(str(path.relative_to(_ALPHAHEBE_ROOT)))
    assert violations == []


def test_measurement_provider_is_required_only_at_its_explicit_adapter() -> None:
    script = """
import importlib.abc
import sys

class NoDiana(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "alphadiana" or fullname.startswith("alphadiana."):
            raise ModuleNotFoundError("Diana is unavailable", name=fullname)

sys.meta_path.insert(0, NoDiana())
from alphahebe.optimization.lifecycle.contracts.improvement import Observation
from alphahebe.optimization.lifecycle import PromptOptimizationController
try:
    import alphahebe.integrations.diana.runtime.measurement_observation
except ModuleNotFoundError as error:
    assert error.name == "alphadiana"
else:
    raise AssertionError("The concrete measurement adapter requires Diana")
assert not any(name == "alphadiana" or name.startswith("alphadiana.") for name in sys.modules)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script], capture_output=True, text=True, timeout=30
    )
    assert completed.returncode == 0, completed.stderr


def test_runtime_uses_only_public_diana_modules() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*.py")
        if any(
            module.startswith("alphadiana.")
            and any(part.startswith("_") for part in module.split(".")[1:])
            for module in _imported_modules(path)
        )
    ]
    assert violations == []

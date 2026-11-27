"""Keep AlphaHebe package ownership independent and discoverable."""

from __future__ import annotations

import ast
import configparser
import subprocess
import sys
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).parents[2]
_ALPHAHEBE_ROOT = _REPOSITORY_ROOT / "alphahebe"


def test_core_and_source_runtime_import_without_target_projects():
    script = """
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
from alphahebe.control import WorkflowOptimizationController
from alphahebe.optimizer.workflow import AgentWorkflowOptimizer
from alphahebe.integrations.diana.container_source import DockerSourceRunner
from alphahebe.integrations.prompt_workflow import PromptWorkflowAdapter
from alphahebe.search.model.training import ModelTrainingRequest
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.jobs import VerlTrainingBackend
from alphahebe.backends.verl.hf_training import run_hf_training
from alphahebe.backends.verl.native_training import run_native_training
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=_REPOSITORY_ROOT)


def test_only_the_external_training_engine_uses_a_source_submodule() -> None:
    modules = configparser.ConfigParser()
    modules.read(_REPOSITORY_ROOT / ".gitmodules")
    assert set(modules.sections()) == {'submodule "third_party/verl"'}
    assert modules['submodule "third_party/verl"']["path"] == "third_party/verl"
    assert modules['submodule "third_party/verl"']["url"] == (
        "https://github.com/verl-project/verl.git"
    )


def _imported_modules(path: Path) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or "")
    return tuple(modules)


def test_apollo_imports_are_limited_to_the_versioned_optional_runtime_port() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*.py")
        if any(
            (module == "alphaapollo" or module.startswith("alphaapollo."))
            and not (
                path.relative_to(_ALPHAHEBE_ROOT).as_posix() == "integrations/apollo/runtime.py"
                and module == "alphaapollo.native_runtime"
            )
            for module in _imported_modules(path)
        )
    ]

    assert violations == []


def test_apollo_rollout_consumer_uses_verl_row_builder() -> None:
    consumer = _ALPHAHEBE_ROOT / "integrations/apollo/on_policy/rollout/reasoning_consumer.py"
    imports = _imported_modules(consumer)

    assert "alphahebe.backends.verl.rollout_tensors" in imports
    assert "alphahebe.integrations.apollo.adapters.rollout_tensors" not in imports


def test_search_does_not_import_concrete_methods() -> None:
    search_root = _ALPHAHEBE_ROOT / "search"
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in search_root.rglob("*.py")
        if any(
            module in {"alphahebe.text_opt_methods"}
            or module.startswith(("alphahebe.text_opt_methods.", "alphahebe.workflows."))
            for module in _imported_modules(path)
        )
    ]

    assert violations == []


def test_artifacts_do_not_import_search_or_integrations() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in (_ALPHAHEBE_ROOT / "artifacts").rglob("*.py")
        if any(
            module.startswith(("alphahebe.search", "alphahebe.integrations"))
            for module in _imported_modules(path)
        )
    ]
    assert violations == []


def test_composition_does_not_import_private_run_storage() -> None:
    composition_roots = tuple(
        _ALPHAHEBE_ROOT / name
        for name in ("workflows", "improvement_service", "pipeline", "experiments")
    )
    violations = [
        str(path.relative_to(_REPOSITORY_ROOT))
        for root in composition_roots
        for path in root.rglob("*.py")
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
    experiments_root = _ALPHAHEBE_ROOT / "experiments"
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
from alphahebe.control.improvement.contracts import Observation
from alphahebe.control import PromptOptimizationController
try:
    import alphahebe.integrations.diana.measurement_observation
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

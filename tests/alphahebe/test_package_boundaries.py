"""Keep AlphaHebe package ownership independent and discoverable."""

from __future__ import annotations

import ast
import configparser
from pathlib import Path

_REPOSITORY_ROOT = Path(__file__).parents[2]
_ALPHAHEBE_ROOT = _REPOSITORY_ROOT / "alphahebe"


def test_diana_submodule_is_declared_at_repository_root() -> None:
    modules = configparser.ConfigParser()
    modules.read(_REPOSITORY_ROOT / ".gitmodules")
    assert set(modules.sections()) == {'submodule "alphadiana"', 'submodule "alphaapollo"'}
    assert modules['submodule "alphadiana"']["path"] == "alphadiana"
    assert modules['submodule "alphadiana"']["url"] == (
        "https://example.invalid/private-reference"
    )
    assert modules['submodule "alphaapollo"']["path"] == "alphaapollo"
    assert modules['submodule "alphaapollo"']["url"] == (
        "https://example.invalid/private-reference"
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


def test_only_optional_training_integration_imports_alphaapollo() -> None:
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in _ALPHAHEBE_ROOT.rglob("*.py")
        if not path.is_relative_to(_ALPHAHEBE_ROOT / "integrations" / "apollo")
        if any(
            module == "alphaapollo" or module.startswith("alphaapollo.")
            for module in _imported_modules(path)
        )
    ]

    assert violations == []


def test_search_does_not_import_concrete_methods() -> None:
    search_root = _ALPHAHEBE_ROOT / "search"
    violations = [
        str(path.relative_to(_ALPHAHEBE_ROOT))
        for path in search_root.rglob("*.py")
        if any(
            module == "alphahebe.methods" or module.startswith("alphahebe.methods.")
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
    composition_root = _REPOSITORY_ROOT / "alphaapollo" / "applications" / "optimization"
    violations = [
        str(path.relative_to(_REPOSITORY_ROOT))
        for path in composition_root.rglob("*.py")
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


def test_experiments_keeps_apollo_imports_lazy() -> None:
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
                module == "alphahebe.integrations.apollo"
                or module.startswith("alphahebe.integrations.apollo.")
                for module in imported
            ):
                violations.append(str(path.relative_to(_ALPHAHEBE_ROOT)))
    assert violations == []

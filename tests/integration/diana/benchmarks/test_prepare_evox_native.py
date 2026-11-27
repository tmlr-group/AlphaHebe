"""Portable catalog preparation validates original bytes without executing them."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("alphadiana.benchmarks.base")

from alphadiana.benchmarks.evox.catalog import validate_native_task
from alphadiana.benchmarks.evox_problems import source_tree_digest

EXAMPLE = Path(__file__).resolve().parents[4] / "examples/integrations/prepare_evox_native.py"


@pytest.fixture
def preparer():
    spec = importlib.util.spec_from_file_location("hebe_prepare_evox_native", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "another user" / "SkyDiscover"
    task = root / "benchmarks/math/circle_packing"
    (task / "evaluator").mkdir(parents=True)
    (task / "initial_program.py").write_text(
        "raise AssertionError('Preparation must not execute the seed')\n"
        "def run_packing():\n    raise NotImplementedError\n"
    )
    (task / "evaluator.py").write_text(
        "raise AssertionError('Preparation must not execute the verifier')\n"
        "def evaluate(path):\n    raise NotImplementedError\n"
        "def run_with_timeout(path, timeout_seconds=20):\n    raise NotImplementedError\n"
        "def validate_packing(centers, radii):\n    raise NotImplementedError\n"
    )
    (task / "config.yaml").write_text(
        yaml.safe_dump({"prompt": {"system_message": "CONSTRUCTED original public task: 圆。\n"}})
    )
    (task / "requirements.txt").write_text("numpy\nscipy>=1.14\n")
    (task / "evaluator/requirements.txt").write_text("# Verifier requirements\nnumpy\n")
    (task / "evaluator/README.md").write_text("All original verifier assets remain unchanged.\n")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    git("init", "-q")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "Original fixture",
    )
    return root, task, git("rev-parse", "HEAD"), git


def _resolved(catalog, parent):
    task = dict(catalog["tasks"][0])
    for key in (
        "source_repository",
        "seed_file",
        "evaluator_file",
        "evaluator_tree",
        "official_config",
    ):
        assert not Path(task[key]).is_absolute()
        task[key] = str((parent / task[key]).resolve())
    return task


def test_prepares_original_relative_assets_without_mutation_or_execution(
    preparer, checkout, tmp_path
):
    root, task_root, revision, git = checkout
    before = {
        path.relative_to(task_root): path.read_bytes()
        for path in task_root.rglob("*")
        if path.is_file()
    }
    output = tmp_path / "portable results" / "catalog.json"
    catalog = preparer.prepare_catalog(root, revision, "circle_packing_square", output)
    assert json.loads(output.read_text()) == catalog
    task = _resolved(catalog, output.parent)
    assert task["evaluator_tree_sha256"] == source_tree_digest(task_root)
    assert task["evaluator_sha256"] == hashlib.sha256(before[Path("evaluator.py")]).hexdigest()
    assert task["dependency_requirements"] == ["numpy", "scipy>=1.14"]
    assert task["public_prompt"] == "CONSTRUCTED original public task: 圆。\n"
    for authority in ("search", "promotion"):
        assert validate_native_task(task, authority)["source_revision"] == revision
    assert before == {
        path.relative_to(task_root): path.read_bytes()
        for path in task_root.rglob("*")
        if path.is_file()
    }
    assert git("status", "--porcelain", "--untracked-files=all") == ""


@pytest.mark.parametrize("invalid", ["dirty", "revision", "inside", "existing", "unsupported"])
def test_refuses_invalid_inputs_before_creating_catalog(preparer, checkout, tmp_path, invalid):
    root, task, revision, _ = checkout
    output = tmp_path / "new" / "catalog.json"
    task_id = "circle_packing_square"
    if invalid == "dirty":
        (task / "initial_program.py").write_text("changed original\n")
    elif invalid == "revision":
        revision = "0" * 40
    elif invalid == "inside":
        output = root / "generated.json"
    elif invalid == "existing":
        output.parent.mkdir()
        output.write_text("retained caller material")
    else:
        task_id = "unimplemented_benchmark"
    with pytest.raises((ValueError, FileExistsError)):
        preparer.prepare_catalog(root, revision, task_id, output)
    if invalid == "existing":
        assert output.read_text() == "retained caller material"
    else:
        assert not output.exists()


@pytest.mark.parametrize("invalid", ["symlink", "task-symlink", "interface", "requirements"])
def test_rejects_unsupported_original_asset_shapes(preparer, checkout, tmp_path, invalid):
    root, task, _, git = checkout
    if invalid == "symlink":
        (task / "outside.py").symlink_to(tmp_path / "outside.py")
    elif invalid == "task-symlink":
        moved = task.with_name("relocated-circle")
        task.rename(moved)
        task.symlink_to(moved, target_is_directory=True)
    elif invalid == "interface":
        (task / "initial_program.py").write_text("def unrelated(): pass\n")
    else:
        (task / "requirements.txt").write_text("numpy @ https://example.invalid/numpy.whl\n")
    git("add", ".")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "Unsupported fixture",
    )
    output = tmp_path / "new" / "catalog.json"
    with pytest.raises(ValueError):
        preparer.prepare_catalog(root, git("rev-parse", "HEAD"), "circle_packing_square", output)
    assert not output.exists()


def test_exclusive_publication_retains_a_competing_output(
    preparer, checkout, tmp_path, monkeypatch
):
    root, _, revision, _ = checkout
    output = tmp_path / "new results" / "catalog.json"

    def competing_writer(temporary, destination):
        assert destination == output and Path(temporary).is_file()
        output.write_text("Another writer's material")
        raise FileExistsError("Constructed publication race")

    monkeypatch.setattr(preparer.os, "link", competing_writer)
    with pytest.raises(FileExistsError):
        preparer.prepare_catalog(root, revision, "circle_packing_square", output)
    assert output.read_text() == "Another writer's material"
    assert list(output.parent.glob(".catalog-*")) == []


@pytest.mark.parametrize("help_only", [True, False])
def test_cli_help_and_missing_dependency_diagnostic_without_optional_packages(tmp_path, help_only):
    script = """
import importlib.abc,runpy,sys
class WithoutDependencies(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'packaging','alphadiana'}:
   raise ModuleNotFoundError('Constructed missing optional dependency',name=fullname)
sys.meta_path.insert(0,WithoutDependencies())
source=sys.argv[1]
sys.argv=[source,*sys.argv[2:]]
runpy.run_path(source,run_name='__main__')
"""
    args = (
        ["--help"]
        if help_only
        else [
            "--repository",
            str(tmp_path),
            "--revision",
            "0" * 40,
            "--task",
            "circle_packing_square",
            "--output",
            str(tmp_path / "catalog.json"),
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(EXAMPLE), *args],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if help_only:
        assert result.returncode == 0 and "--repository" in result.stdout
    else:
        assert (
            result.returncode == 1
            and "Preparation dependency missing (alphadiana)" in result.stderr
        )
        assert "[diana,evox-native]" in result.stderr and "Traceback" not in result.stderr
    assert not (tmp_path / "catalog.json").exists()


def test_cli_needs_no_model_auth_and_accepts_paths_with_spaces(checkout, tmp_path):
    root, _, revision, _ = checkout
    output = tmp_path / "new results" / "catalog.json"
    environment = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    for key in ("OPENAI_API_KEY", "HEBE_PI_API_KEY", "HEBE_SOURCE_TOKEN"):
        environment.pop(key, None)
    result = subprocess.run(
        [
            sys.executable,
            str(EXAMPLE),
            "--repository",
            str(root),
            "--revision",
            revision,
            "--task",
            "circle_packing_square",
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=20,
        env=environment,
    )
    assert result.returncode == 0, result.stderr
    assert "Prepared circle_packing_square" in result.stdout
    assert json.loads(output.read_text())["schema_version"] == 1

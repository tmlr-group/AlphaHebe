"""A wheel cannot authorize its own provider code by claiming a trusted commit."""

import importlib.util
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest


@pytest.fixture
def freezer():
    path = Path(__file__).resolve().parents[4] / "scripts" / "freeze_diana_provenance.py"
    spec = importlib.util.spec_from_file_location("freeze_diana_provenance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.freeze


@pytest.fixture
def provider(tmp_path):
    source = tmp_path / "provider"
    package = source / "alphadiana"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VERSION = 'fixture'\n")
    (package / "runner.py").write_text("def run(): return 'trusted'\n")
    (package / "README.md").write_text("Source-only documentation.\n")
    (package / "recipe.json").write_text('{"limit": 1}\n')

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args]).decode().strip()

    git("init", "--quiet")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("add", "alphadiana")
    git("commit", "--quiet", "-m", "Create trusted fixture")
    commit = git("rev-parse", "HEAD")

    def wheel(*, altered=None, omitted=None):
        destination = tmp_path / "provider.whl"
        with ZipFile(destination, "w") as archive:
            for path in sorted(package.iterdir()):
                if path.name in {"README.md", omitted}:
                    continue
                data = path.read_bytes()
                if altered == path.name:
                    data += b"# forged content"
                archive.writestr("alphadiana/" + path.name, data)
            archive.writestr("alphadiana-0.1.dist-info/METADATA", "Name: alphadiana\n")
        return destination

    return source, commit, wheel


def test_anchor_binds_tracked_source_and_shipped_resources(freezer, provider):
    source, commit, wheel = provider
    anchor = freezer(source, wheel(), commit)
    assert anchor["commit"] == commit
    assert set(anchor["source_files"]) == {"__init__.py", "runner.py", "recipe.json", "README.md"}
    assert set(anchor["wheel_files"]) == {"__init__.py", "runner.py", "recipe.json"}
    assert all(
        anchor["source_files"][name] == value for name, value in anchor["wheel_files"].items()
    )
    assert str(source) not in str(anchor)


@pytest.mark.parametrize("member", ["runner.py", "recipe.json"])
def test_anchor_rejects_forged_wheel_code_or_resources(freezer, provider, member):
    source, commit, wheel = provider
    with pytest.raises(ValueError, match="does not match pinned source"):
        freezer(source, wheel(altered=member), commit)


def test_anchor_rejects_omitted_code(freezer, provider):
    source, commit, wheel = provider
    with pytest.raises(ValueError, match="omits Python modules"):
        freezer(source, wheel(omitted="runner.py"), commit)


def test_anchor_rejects_dirty_or_different_source(freezer, provider):
    source, commit, wheel = provider
    archive = wheel()
    with pytest.raises(ValueError, match="selected pin"):
        freezer(source, archive, "0" * 40)
    (source / "alphadiana" / "runner.py").write_text("changed = True\n")
    with pytest.raises(ValueError, match="must be clean"):
        freezer(source, archive, commit)

"""Provider build provenance and candidate-only CI dependency overrides."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "prepare_ci_dependencies", ROOT / "scripts/prepare_ci_dependencies.py"
)
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)
BUILD = {
    "python": "3.13.18",
    "uv": "0.13.7",
    "setuptools": "84.2.1",
    "source_date_epoch": 1700000000,
    "pythonhashseed": 0,
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "core"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "config", "user.name", "CI fixture")
    git(root, "remote", "add", "origin", "https://example.invalid/private-reference")
    (root / "content.txt").write_text("approved bytes")
    git(root, "add", ".")
    git(root, "commit", "-qm", "fixture")
    return root


def test_source_inputs_are_explicit_committed_files(repository, tmp_path):
    preparation.checked_repository(repository, "AlphaCore")
    assert preparation.committed_file(repository, repository / "content.txt") == b"approved bytes"
    (repository / "content.txt").write_text("dirty working tree")
    with pytest.raises(ValueError, match="committed Core file"):
        preparation.committed_file(repository, repository / "content.txt")
    with pytest.raises(ValueError):
        preparation.committed_file(repository, tmp_path / "outside")
    git(repository, "remote", "set-url", "origin", "https://example.invalid/foreign")
    with pytest.raises(ValueError, match="canonical AlphaCore"):
        preparation.checked_repository(repository, "AlphaCore")


@pytest.mark.parametrize("wrong_hash", [False, True])
def test_build_uses_exact_git_archive_and_deterministic_inputs(
    repository, tmp_path, monkeypatch, wrong_hash
):
    revision = git(repository, "rev-parse", "HEAD")
    (repository / "content.txt").write_text("uncommitted bytes must not be built")
    package = {
        "source": {"revision": revision, "subdirectory": "."},
        "wheel_filename": "alphacore-0.1.0-py3-none-any.whl",
        "sha256": "0" * 64 if wrong_hash else hashlib.sha256(b"approved bytes").hexdigest(),
    }
    calls = []
    real_run = subprocess.run

    def run(command, **kwargs):
        if command[0] != "/explicit/uv":
            return real_run(command, **kwargs)
        calls.append((command, kwargs))
        source = Path(command[-1])
        output = Path(command[command.index("--out-dir") + 1])
        (output / package["wheel_filename"]).write_bytes((source / "content.txt").read_bytes())
        return subprocess.CompletedProcess(command, 0, b"constructed builder output", b"")

    monkeypatch.setattr(preparation.subprocess, "run", run)
    monkeypatch.setenv("PYTHONPATH", "/foreign/import/path")
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1")
    args = (
        repository,
        package,
        tmp_path / "build",
        Path("/explicit/python"),
        Path("/explicit/uv"),
        tmp_path / "cache",
        BUILD,
    )
    if wrong_hash:
        with pytest.raises(ValueError, match="differs from the approved manifest"):
            preparation.build_wheel(*args)
    else:
        result = preparation.build_wheel(*args)
        assert result["wheel"].read_bytes() == b"approved bytes"
        assert result["source"]["revision"] == revision
        assert len(result["archive_sha256"]) == 64
    command, options = calls.pop()
    assert not calls
    assert {"--offline", "--no-build-isolation", "--no-sources", "--wheel"} <= set(command)
    assert command[command.index("--python") + 1] == "/explicit/python"
    assert options["env"]["SOURCE_DATE_EPOCH"] == "1700000000"
    assert options["env"]["PYTHONHASHSEED"] == "0"
    assert "PYTHONPATH" not in options["env"]


@pytest.mark.parametrize("mutation", [None, "plugin", "python", "setuptools", "uv", "system"])
def test_builder_rejects_wrong_versions_and_external_plugins(monkeypatch, mutation):
    actual = {
        "python": "3.13.18",
        "implementation": "cpython",
        "isolated": True,
        "packages": {"pip": "25.3", "setuptools": "84.2.1"},
    }
    if mutation == "plugin":
        actual["packages"]["setuptools-scm"] = "9.0.0"
    elif mutation == "python":
        actual["python"] = "3.13.17"
    elif mutation == "setuptools":
        actual["packages"]["setuptools"] = "82.0.0"
    elif mutation == "system":
        actual["isolated"] = False

    def output(command, **kwargs):
        if command[-1] == "--version":
            return "uv 0.13.6\n" if mutation == "uv" else "uv 0.13.7\n"
        return json.dumps(actual)

    monkeypatch.setattr(preparation.subprocess, "check_output", output)
    if mutation is None:
        assert preparation.check_builder(Path("python"), Path("uv"), BUILD) == actual
    else:
        with pytest.raises(ValueError):
            preparation.check_builder(Path("python"), Path("uv"), BUILD)


def test_prepare_overrides_only_candidate_and_never_builds_unselected_providers(
    repository, tmp_path, monkeypatch
):
    revision = git(repository, "rev-parse", "HEAD")
    names = {
        "alphacore",
        "alphacore-cli",
        "alphacore-gui",
        "alphaapollo",
        "alphadiana",
        "alphahebe",
    }
    manifest = {
        "build": BUILD,
        "packages": {name: {"source": {"revision": revision}} for name in names},
    }
    path = repository / "combination.json"
    path.write_text(json.dumps(manifest))
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "manifest fixture")
    built = []
    checked = []

    def build(checkout, package, destination, *args):
        built.append(destination.name)
        destination.mkdir()
        wheel = destination / (destination.name.replace("-", "_") + "-0.1.0-py3-none-any.whl")
        wheel.write_bytes(b"constructed wheel")
        return {"wheel": wheel, "wheel_sha256": "a" * 64}

    def validate(manifest_path, wheelhouse, *, selected):
        checked.append(selected)
        assert len(list(wheelhouse.glob("*.whl"))) == 2
        return manifest, {"selected_packages": sorted(selected), "full_combination": False}

    def requirements(manifest, wheelhouse, *, selected):
        lines = []
        for name in sorted(names):
            target = wheelhouse / (name if name in selected else ".not-selected/" + name)
            lines.append(f"{name} @ {target.as_uri()}#sha256={'a' * 64}\n")
        return "".join(lines)

    monkeypatch.setattr(
        preparation,
        "load_combination_tool",
        lambda _: SimpleNamespace(
            read_manifest=lambda _: (manifest, "b" * 64),
            validate=validate,
            requirements=requirements,
        ),
    )
    monkeypatch.setattr(preparation, "check_builder", lambda *args: {"checked": True})
    monkeypatch.setattr(preparation, "build_wheel", build)
    wheelhouse = tmp_path / "wheels"
    report = preparation.prepare(
        repository, path, None, wheelhouse, Path("python"), Path("uv"), tmp_path / "cache"
    )
    assert built == ["alphacore", "alphacore-cli"]
    assert checked == [{"alphacore", "alphacore-cli"}]
    constraints = (wheelhouse / "constraints.txt").read_text()
    assert "alphahebe @ " not in constraints
    for name in ("alphadiana", "alphaapollo", "alphacore-gui"):
        assert f".not-selected/{name}#" in constraints
    assert len(constraints.splitlines()) == 5
    assert report["candidate_override"] == "alphahebe"
    assert json.loads((wheelhouse / "prepared.json").read_text()) == report
    with pytest.raises(FileExistsError):
        preparation.prepare(
            repository, path, None, wheelhouse, Path("python"), Path("uv"), tmp_path / "cache"
        )


@pytest.mark.parametrize("invalid", ["source_commit", "diana_pin"])
def test_unavailable_or_wrong_source_fails_before_build_output(
    repository, tmp_path, monkeypatch, invalid
):
    revision = git(repository, "rev-parse", "HEAD")
    manifest = {
        "build": BUILD,
        "packages": {
            "alphacore": {
                "source": {"revision": "0" * 40 if invalid == "source_commit" else revision}
            },
            "alphacore-cli": {"source": {"revision": revision}},
            "alphadiana": {"source": {"revision": "0" * 40}},
        },
    }
    path = repository / "combination.json"
    path.write_text(json.dumps(manifest))
    git(repository, "add", ".")
    git(repository, "commit", "-qm", "invalid source fixture")
    monkeypatch.setattr(
        preparation,
        "load_combination_tool",
        lambda _: SimpleNamespace(
            read_manifest=lambda _: (manifest, "b" * 64),
        ),
    )
    monkeypatch.setattr(
        preparation, "check_builder", lambda *args: pytest.fail("Source preflight must run first")
    )
    diana = None
    if invalid == "diana_pin":
        diana = tmp_path / "diana"
        diana.mkdir()
        git(diana, "init", "-q")
        git(diana, "remote", "add", "origin", "https://example.invalid/private-reference")
    wheelhouse = tmp_path / "wheels"
    with pytest.raises((ValueError, subprocess.CalledProcessError)):
        preparation.prepare(
            repository, path, diana, wheelhouse, Path("python"), Path("uv"), tmp_path / "cache"
        )
    assert not wheelhouse.exists()


def test_workflow_preserves_job_scope_and_has_no_first_party_submodule_setup():
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    workflow = yaml.safe_load(text)
    assert set(workflow["jobs"]) == {"core", "pi-runtime", "diana-integration", "optional-methods"}
    assert workflow["jobs"]["core"]["strategy"]["matrix"]["python"] == ["3.10", "3.12", "3.13"]
    assert "submodule update" not in text
    for job, value in workflow["jobs"].items():
        repositories = [step.get("with", {}).get("repository") for step in value["steps"]]
        assert repositories.count("release-owner/AlphaCore") == 1
        assert repositories.count("release-owner/AlphaDiana") == (job == "diana-integration")
        assert not any(repository and "AlphaApollo" in repository for repository in repositories)
        installers = [
            step["run"] for step in value["steps"] if "run" in step and "-e '.[" in step["run"]
        ]
        assert len(installers) == 1
        assert '-c "$RUNNER_TEMP/alpha-providers/constraints.txt"' in installers[0]

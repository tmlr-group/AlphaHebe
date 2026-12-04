"""Attest native training inputs without requiring Apollo or allocating workers."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from alphahebe.backends.verl.runtime import provenance
from alphahebe.runs import provenance as implementation


def test_yaml_training_resources_change_implementation_identity(tmp_path, monkeypatch):
    root = tmp_path / "alphahebe"
    module = root / "runs" / "provenance.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fixture implementation\n")
    configuration = root / "integrations" / "verl" / "configs" / "grpo.yaml"
    configuration.parent.mkdir(parents=True)
    configuration.write_text("algorithm: grpo\n")
    monkeypatch.setattr(implementation, "__file__", str(module))
    monkeypatch.setattr(implementation, "version", lambda name: "fixture-version")
    before = implementation.implementation_identity()["code_digest"]
    configuration.write_text("algorithm: grpo\nlearning_rate: 0.01\n")
    after = implementation.implementation_identity()["code_digest"]
    assert after != before
    (root / "README.md").write_text("Documentation only.\n")
    assert implementation.implementation_identity()["code_digest"] == after


@pytest.mark.parametrize("resource", ["bridge.mjs", "extension.ts", "SKILL.md", "worker.c"])
def test_executable_resources_change_implementation_identity(tmp_path, monkeypatch, resource):
    root = tmp_path / "alphahebe"
    module = root / "runs" / "provenance.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fixture implementation\n")
    asset = root / resource
    asset.write_text("original\n")
    monkeypatch.setattr(implementation, "__file__", str(module))
    monkeypatch.setattr(implementation, "version", lambda _: "fixture-version")
    before = implementation.implementation_identity()["code_digest"]
    asset.write_text("changed\n")
    assert implementation.implementation_identity()["code_digest"] != before


@pytest.mark.parametrize("source_state", ["clean", "wrong_commit", "dirty"])
def test_runtime_attests_direct_verl_checkout_only(tmp_path, monkeypatch, source_state):
    checkout = tmp_path / "operator-selected-engine"
    package = checkout / "verl"
    package.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: fixture\n")
    pin = "1876b06d0a3e4e71e06230be10af14492ca8a75b"
    looked_up = []

    def find_spec(name):
        looked_up.append(name)
        assert name == "verl", "training must not look up an Apollo installation"
        return SimpleNamespace(origin=str(package / "__init__.py"))

    def output(argv, **kwargs):
        assert argv[:3] == ["git", "-C", str(checkout)]
        if argv[3:] == ["rev-parse", "HEAD"]:
            return "0" * 40 if source_state == "wrong_commit" else pin
        assert argv[3:] == ["status", "--porcelain", "--untracked-files=all"]
        return " M verl/protocol.py\n" if source_state == "dirty" else ""

    monkeypatch.setattr(provenance.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(provenance.subprocess, "check_output", output)
    monkeypatch.setattr(provenance, "implementation_identity", lambda: {"package": "alphahebe"})
    monkeypatch.setattr(provenance, "version", lambda name: "fixture-version")
    if source_state == "clean":
        result = provenance.verify_runtime()
        assert result["commits"] == {"verl": pin}
        assert result["origins"] == {"verl": str(checkout)}
    else:
        with pytest.raises(
            RuntimeError, match="pin" if source_state == "wrong_commit" else "clean"
        ):
            provenance.verify_runtime()
    assert looked_up == ["verl"]


@pytest.mark.parametrize("source_state", ["clean", "wrong_commit", "dirty", "untracked", "wheel"])
def test_external_engine_origin_is_checked_with_actual_git(tmp_path, monkeypatch, source_state):
    """A temporary external checkout exercises Git, never an installed trainer."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "unused-global-gitconfig"))
    checkout = tmp_path / "outside-hebe" / "engine"
    package = checkout / "verl"
    package.mkdir(parents=True)
    entry = package / "__init__.py"
    entry.write_text("# inert engine fixture\n")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(checkout), *args], text=True).strip()

    if source_state == "wheel":
        commit = "0" * 40
    else:
        git("init", "--quiet")
        git("add", "verl/__init__.py")
        git(
            "-c",
            "user.name=Hebe provenance fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "Inert engine fixture",
        )
        commit = git("rev-parse", "HEAD")
    if source_state == "dirty":
        entry.write_text("# modified engine fixture\n")
    elif source_state == "untracked":
        (checkout / "untracked_engine_state.py").write_text("# untracked fixture\n")

    resources = tmp_path / "pin-resources"
    resources.mkdir()
    pin = "0" * 40 if source_state == "wrong_commit" else commit
    (resources / "pin.json").write_text(json.dumps({"verl": pin}))

    def files(package_name):
        assert package_name == "alphahebe.backends.verl"
        return resources

    def find_spec(name):
        assert name == "verl"
        return SimpleNamespace(origin=str(entry))

    monkeypatch.setattr(provenance, "files", files)
    monkeypatch.setattr(provenance.importlib.util, "find_spec", find_spec)
    monkeypatch.setattr(provenance, "implementation_identity", lambda: {"package": "alphahebe"})
    monkeypatch.setattr(provenance, "version", lambda _: "fixture-version")
    if source_state == "clean":
        result = provenance.verify_runtime()
        assert result["origins"] == {"verl": str(checkout)}
        assert result["commits"] == {"verl": commit}
    else:
        message = {
            "wrong_commit": "training pin",
            "dirty": "clean",
            "untracked": "clean",
            "wheel": "pinned Git checkout",
        }[source_state]
        with pytest.raises(RuntimeError, match=message):
            provenance.verify_runtime()

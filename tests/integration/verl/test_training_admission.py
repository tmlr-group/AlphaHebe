"""Public training entries attest source before importing allocation code.

Tiny real Git checkouts exercise admission independently of CUDA and verl's
optional import graph. Native fit-loop tests separately use the actual pinned
engine, doubling only allocation/compute.
"""

import builtins
import importlib.util
import json
import subprocess
from types import SimpleNamespace

import pytest

from alphahebe.backends.verl.offline import off_policy
from alphahebe.backends.verl.runtime import provenance


@pytest.fixture
def engine_checkout(tmp_path, monkeypatch):
    root = tmp_path / "engine"
    package = root / "verl"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "raise AssertionError('engine imported before admission')\n"
    )

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True, stderr=subprocess.PIPE
        ).strip()

    git("init", "-q")
    git("add", "verl")
    git(
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-qm",
        "Fixture engine",
    )
    revision = git("rev-parse", "HEAD")
    pins = tmp_path / "pins"
    pins.mkdir()
    (pins / "pin.json").write_text(json.dumps({"verl": revision}))
    monkeypatch.setattr(provenance, "files", lambda _: pins)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        provenance.importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(origin=str(package / "__init__.py"))
            if name == "verl"
            else find_spec(name)
        ),
    )
    # Dependency/implementation measurement is independent of the real Git gate.
    monkeypatch.setattr(provenance, "implementation_identity", lambda: {"fixture": True})
    monkeypatch.setattr(provenance, "version", lambda _: "fixture")
    return root, pins, revision


def _entry(name):
    if name.startswith("core_"):
        return pytest.importorskip("alphacore_cli.off_policy").main_entry
    if name.startswith("main_"):
        return off_policy.main_entry
    pytest.importorskip("torch")
    from alphahebe.backends.verl.offline import dpo

    return getattr(dpo, name)


ENTRIES = ["main_sft", "main_dpo", "core_sft", "core_dpo", "run_dpo", "build_dpo_trainer"]


@pytest.mark.parametrize("entrypoint", ENTRIES)
@pytest.mark.parametrize("state", ["not_git", "wrong_commit", "dirty"])
def test_public_training_rejects_untrusted_engine_before_native_import(
    engine_checkout, monkeypatch, entrypoint, state
):
    root, pins, _ = engine_checkout
    call = _entry(entrypoint)
    if state == "not_git":
        # Keep the genuine checkout untouched; select an unowned package instead.
        origin = root.parent / "unowned" / "verl" / "__init__.py"
        origin.parent.mkdir(parents=True)
        origin.write_text("")
        monkeypatch.setattr(
            provenance.importlib.util, "find_spec", lambda _: SimpleNamespace(origin=str(origin))
        )
        message = "pinned Git checkout"
    elif state == "wrong_commit":
        (pins / "pin.json").write_text(json.dumps({"verl": "0" * 40}))
        message = "training pin"
    else:
        (root / "verl" / "untracked.py").write_text("# unreviewed engine change\n")
        message = "source must be clean"

    original = builtins.__import__

    def forbid_native(name, *args, **kwargs):
        if name == "verl" or name.startswith("verl.") or name == "torchdata.stateful_dataloader":
            pytest.fail(f"unverified source reached allocation imports: {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", forbid_native)
    config = {
        "model": {"path": "/operator/model"},
        "data": {"train_files": "/operator/data"},
        "alphahebe": {"off_policy_algo": "sft" if entrypoint.endswith("sft") else "dpo"},
    }
    with pytest.raises(RuntimeError, match=message):
        call(config)


@pytest.mark.parametrize("entrypoint", ENTRIES)
def test_public_training_accepts_clean_exact_source_before_native_import(
    engine_checkout, monkeypatch, entrypoint
):
    root, _, revision = engine_checkout
    call = _entry(entrypoint)
    actual = provenance.verify_runtime()
    assert actual["commits"] == {"verl": revision}
    assert actual["origins"] == {"verl": str(root)}
    verified = []
    verify = provenance.verify_runtime

    def record_admission():
        result = verify()
        verified.append(result["commits"]["verl"])
        return result

    monkeypatch.setattr(provenance, "verify_runtime", record_admission)
    original = builtins.__import__

    class AllocationBoundaryReached(Exception):
        pass

    def stop_at_native(name, *args, **kwargs):
        if name.startswith("verl.") or name == "torchdata.stateful_dataloader":
            assert verified == [revision]
            raise AllocationBoundaryReached
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", stop_at_native)
    config = {
        "model": {"path": "/operator/model"},
        "data": {"train_files": "/operator/data"},
        "alphahebe": {"off_policy_algo": "sft" if entrypoint.endswith("sft") else "dpo"},
    }
    with pytest.raises(AllocationBoundaryReached):
        call(config)

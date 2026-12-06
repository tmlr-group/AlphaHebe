"""The consumer verifier rejects bad inputs before invoking the target Python."""

import copy
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.wheels import wheel

spec = spec_from_file_location(
    "hebe_consumer_release",
    Path(__file__).resolve().parents[2] / "scripts/distribution/verify_release.py",
)
verifier = module_from_spec(spec)
spec.loader.exec_module(verifier)


@pytest.fixture
def bundle(tmp_path):
    rows = []
    for name in sorted(verifier.PACKAGES):
        path = tmp_path / (name.replace("-", "_") + "-1.0-py3-none-any.whl")
        wheel(path, name=name)
        fields, _ = verifier.wheel_payload(path)
        row = {
            "name": fields["Name"],
            "version": fields["Version"],
            "filename": path.name,
            "sha256": verifier.sha256(path),
            "requires_dist": fields.get_all("Requires-Dist", []),
        }
        row["url"] = "https://release.example/" + path.name + "#sha256=" + row["sha256"]
        rows.append(row)
    lock = tmp_path / "runtime.lock"
    lock.write_text(
        "\n".join(f"{r['name']} @ {r['url']} --hash=sha256:{r['sha256']}" for r in rows) + "\n"
    )
    approval = {
        "schema": "alphahebe.publication-decision.v1",
        "decision": "approved",
        "release_tag": "test-release",
        "sources": {"hebe": {"commit": "a" * 40}},
        "diana_approval_sha256": "b" * 64,
        "packages": copy.deepcopy(rows),
    }
    approval_path = tmp_path / "publication-approval.json"
    approval_path.write_text(json.dumps(approval))
    manifest = {
        "schema": "alphahebe.coordinated-release.v1",
        "status": "approved_for_publication",
        "release_tag": approval["release_tag"],
        "sources": approval["sources"],
        "approval_record_sha256": approval["diana_approval_sha256"],
        "publication_approval_sha256": verifier.sha256(approval_path),
        "runtime_lock_sha256": verifier.sha256(lock),
        "packages": rows,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return SimpleNamespace(
        manifest=path,
        manifest_sha256=verifier.sha256(path),
        requirements=lock,
        wheelhouse=tmp_path,
        approval=approval_path,
        python=tmp_path / "must-not-run",
        reference_python=None,
        relocated=False,
        pip_report=None,
    )


def verify(args):
    return verifier.verify(
        args.manifest, args.manifest_sha256, args.requirements, args.wheelhouse, args.approval
    )


def rewrite_manifest(args, change):
    value = json.loads(args.manifest.read_text())
    change(value)
    args.manifest.write_text(json.dumps(value))
    # Semantic controls intentionally model independently supplied input digests.
    args.manifest_sha256 = verifier.sha256(args.manifest)


def test_complete_release_is_verified_without_granting_approval(bundle):
    manifest, locked, expected = verify(bundle)
    assert manifest["status"] == "approved_for_publication"
    assert set(locked) == set(expected) == verifier.PACKAGES
    assert all(row["files"] for row in expected.values())


@pytest.mark.parametrize("name", sorted(verifier.PACKAGES))
@pytest.mark.parametrize("operation", ["missing", "duplicate"])
def test_each_manifest_inventory_error_prevents_target_dispatch(
    bundle, monkeypatch, name, operation
):
    def change(manifest):
        rows = manifest["packages"]
        if operation == "missing":
            manifest["packages"] = [row for row in rows if row["name"] != name]
        else:
            rows.append(next(row for row in rows if row["name"] == name))

    rewrite_manifest(bundle, change)
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="exactly once"):
        verifier.install(bundle)
    assert calls == []


@pytest.mark.parametrize("inventory", [[], {}, [42], [{"name": "unapproved-extra"}]])
def test_malformed_manifest_inventory_prevents_dispatch(bundle, monkeypatch, inventory):
    rewrite_manifest(bundle, lambda value: value.update(packages=inventory))
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        verifier.install(bundle)
    assert calls == []


@pytest.mark.parametrize("name", sorted(verifier.PACKAGES))
@pytest.mark.parametrize("operation", ["missing", "duplicate"])
def test_each_lock_inventory_error_prevents_target_dispatch(bundle, monkeypatch, name, operation):
    lines = bundle.requirements.read_text().splitlines()
    chosen = next(line for line in lines if line.startswith(name + " "))
    lines = (
        [line for line in lines if line != chosen] if operation == "missing" else lines + [chosen]
    )
    bundle.requirements.write_text("\n".join(lines))
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        verifier.install(bundle)
    assert calls == []


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        "# comments only\n",
        "-r other.lock\n",
        "--index-url https://example.invalid\n",
        "name @ file:///tmp/a",
    ],
)
def test_empty_or_indirect_lock_cannot_report_install_success(bundle, monkeypatch, replacement):
    bundle.requirements.write_text(replacement)
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        verifier.install(bundle)
    assert calls == []


@pytest.mark.parametrize("change", ["origin", "hash", "conditional", "continuation"])
def test_changed_lock_is_rejected_before_target(bundle, monkeypatch, change):
    text = bundle.requirements.read_text()
    if change == "origin":
        text = text.replace("https://release.example/", "https://other.example/", 1)
    elif change == "hash":
        text = text.replace("--hash=sha256:", "--hash=sha256:0", 1)
    elif change == "conditional":
        text = text.replace(" --hash", ' ; python_version >= "3" --hash', 1)
    else:
        text += "unfinished \\"
    bundle.requirements.write_text(text)
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError):
        verifier.install(bundle)
    assert calls == []


@pytest.mark.parametrize("asset", ["manifest", "approval", "archive"])
def test_changed_trusted_bytes_are_rejected(bundle, asset):
    path = (
        bundle.manifest
        if asset == "manifest"
        else bundle.approval
        if asset == "approval"
        else next(bundle.wheelhouse.glob("*.whl"))
    )
    path.write_bytes(path.read_bytes() + b"\nchanged")
    with pytest.raises(ValueError, match="Digest mismatch"):
        verify(bundle)


def test_pending_candidate_is_not_a_release_approval(bundle):
    rewrite_manifest(bundle, lambda value: value.update(status="pending_review"))
    with pytest.raises(ValueError, match="approved-release"):
        verify(bundle)


def test_original_record_checks_cannot_be_replaced_by_archive_hash_only(tmp_path):
    path = tmp_path / "tampered.whl"
    wheel(path, tamper=True)
    with pytest.raises(ValueError, match="RECORD mismatch"):
        verifier.wheel_payload(path)


def test_relocation_requires_a_verified_reference_environment(bundle, monkeypatch):
    bundle.relocated = True
    calls = []
    monkeypatch.setattr(verifier.subprocess, "run", lambda *a, **kw: calls.append(a))
    with pytest.raises(ValueError, match="independently verified"):
        verifier.install(bundle)
    assert calls == []

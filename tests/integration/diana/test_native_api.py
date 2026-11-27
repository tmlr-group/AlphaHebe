"""Diana's public native API is checked before using optional native operations."""

import pytest

from alphahebe.integrations.diana.runtime.native import native_harness


def test_public_native_port_rejects_an_incompatible_provider(monkeypatch):
    from alphadiana.harness import native

    monkeypatch.setattr(native, "NATIVE_HARNESS_API_VERSION", 2)
    with pytest.raises(RuntimeError, match="API version 1"):
        native_harness()


def test_public_native_port_rejects_a_provider_without_a_contract(monkeypatch):
    from alphadiana.harness import native

    monkeypatch.delattr(native, "NATIVE_HARNESS_API_VERSION")
    with pytest.raises(RuntimeError, match="API version 1"):
        native_harness()


def test_public_native_port_preserves_validation_and_content_identity(tmp_path):
    native = native_harness()
    candidate = tmp_path / "entry.ts"
    candidate.write_text("export default function () {}")
    digest = native.tree_digest(tmp_path)
    native.validate_config(
        {
            "image": "sha256:" + "a" * 64,
            "model": "fixture",
            "api_base": "http://model.invalid/v1",
            "candidate_root": str(tmp_path),
            "candidate_entry": native.relative_file("entry.ts"),
            "candidate_digest": digest,
        }
    )
    candidate.write_text("changed")
    assert native.tree_digest(tmp_path) != digest
    with pytest.raises(ValueError, match="safe relative file"):
        native.relative_file("../entry.ts")

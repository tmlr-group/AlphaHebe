"""Constructed bundles test manifest integrity, not model-format loading."""

import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from alphahebe.artifacts.model import CheckpointFile, ModelCheckpoint


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    for name in ("weights", "config", "tokenizer", "template"):
        (root / name).write_text(name)
    return ModelCheckpoint.capture(
        root, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
    )


def test_manifest_round_trip_and_relocation(bundle, tmp_path):
    assert ModelCheckpoint.from_payload(bundle.to_payload()) == bundle
    copy = tmp_path / "copy"
    shutil.copytree(bundle.directory, copy)
    assert bundle.verify(copy) == copy
    assert replace(bundle, directory=str(copy)).policy == bundle.policy


@pytest.mark.parametrize("mutation", ["add", "remove", "change"])
def test_rejects_any_content_change(bundle, mutation):
    root = Path(bundle.directory)
    if mutation == "add":
        (root / "extra").write_text("extra")
    elif mutation == "remove":
        (root / "config").unlink()
    else:
        (root / "weights").write_text("updated")
    with pytest.raises(ValueError, match="contents differ"):
        bundle.verify()


@pytest.mark.parametrize("path", ["../outside", "/absolute", "a/../b", "a//b", "a\\b", "", "."])
def test_rejects_unsafe_file_paths(path):
    with pytest.raises(ValueError, match="relative POSIX"):
        CheckpointFile(path, 0, "a" * 64)


def test_rejects_symlinks(bundle):
    root = Path(bundle.directory)
    (root / "alias").symlink_to(root / "weights")
    with pytest.raises(ValueError, match="symlinks"):
        bundle.verify()


@pytest.mark.parametrize("component", ["weights", "tokenizer", "template"])
def test_policy_tracks_real_components(bundle, component):
    root = Path(bundle.directory)
    (root / component).write_text("changed")
    changed = ModelCheckpoint.capture(
        root, format="test", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    assert changed.policy != bundle.policy
    names = {
        "weights": "weights_digest",
        "tokenizer": "tokenizer_digest",
        "template": "chat_template_digest",
    }
    for name, field in names.items():
        assert (getattr(changed.policy, field) != getattr(bundle.policy, field)) == (
            name == component
        )


def test_rejects_unknown_payload_codec(bundle):
    with pytest.raises(ValueError, match="unsupported"):
        ModelCheckpoint.from_payload(replace(bundle.to_payload(), codec_version="2"))


def test_rejects_duplicate_and_missing_files(bundle):
    with pytest.raises(ValueError, match="unique and sorted"):
        replace(bundle, files=bundle.files + bundle.files)
    with pytest.raises(ValueError, match="present in bundle"):
        replace(bundle, tokenizer_files=("missing",))


def test_published_directory_resolution_never_reads_weight_contents(bundle, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Resolving a published version attempted a content read")

    monkeypatch.setattr(Path, "open", forbidden)
    assert bundle.resolve_directory() == Path(bundle.directory)


@pytest.mark.parametrize("mutation", ["add", "remove", "resize", "symlink"])
def test_published_directory_rejects_invalid_layout(bundle, mutation):
    root = Path(bundle.directory)
    if mutation == "add":
        (root / "extra").write_text("extra")
    elif mutation == "remove":
        (root / "weights").unlink()
    elif mutation == "resize":
        (root / "weights").write_text("different size")
    else:
        (root / "alias").symlink_to(root / "weights")
    with pytest.raises(ValueError, match="layout|symlinks"):
        bundle.resolve_directory()

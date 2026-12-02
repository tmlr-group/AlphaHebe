"""Whole-bundle edits retain exact source lineage while protecting external settings."""

import json
import subprocess

import pytest

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.bindings.source import SourceMutationPolicy, SourceSelector
from alphahebe.integrations.diana.harnesses.harness_bundle import (
    HarnessBundleArtifactAdapter,
    HarnessBundleFileAdapter,
)
from alphahebe.optimization.methods.text.meta_harness.archive import SourceArchive
from alphahebe.runs import RunRepository


def test_bundle_add_remove_inherit_and_archive(tmp_path):
    root = tmp_path / "seed"
    root.mkdir()
    files = {
        "harness.json": json.dumps(
            {
                "schema": "diana.pi-harness-bundle.v1",
                "extension": "extension.mjs",
                "system_prompt": "system.md",
                "system_prompt_mode": "append",
            }
        ),
        "extension.mjs": "export default pi => {};",
        "system.md": "",
        "old.md": "old helper",
    }
    for name, text in files.items():
        (root / name).write_text(text)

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
        "seed",
    )
    repository = RunRepository(tmp_path / "history")
    repository.create_run("bundle", {"fixture": True})
    policy = SourceMutationPolicy(frozenset({SourceSelector("harness.json", "replace_file")}))
    adapter = HarnessBundleArtifactAdapter(
        repository,
        "bundle",
        revision=git("rev-parse", "HEAD"),
        policy=policy,
        method_id="meta_harness",
    )
    baseline = adapter.seed(root)
    parent = adapter.read_config(baseline)
    port = HarnessBundleFileAdapter(adapter)
    child_files = {**port.files(parent), "helper.mjs": "export const hint = 'new';"}
    del child_files["old.md"]
    child = port.rebuild(parent, child_files)
    version = adapter.materialize_workflow(baseline, child, "candidate-1")
    restored = adapter.read_config(version)
    assert restored == child
    assert "helper.mjs" in restored.files and "old.md" not in restored.files
    assert "helper.mjs" not in parent.files
    archive = SourceArchive(port)
    archive.seed_unscored(parent, "fixture")
    assert archive.request(1, "one mechanism").frontier["edit_scope"] == "full_harness"
    for invalid in [
        {**child_files, "../outside.md": "escape"},
        {**child_files, ".env": "secret"},
        {
            **child_files,
            "harness.json": json.dumps({**json.loads(files["harness.json"]), "model": "changed"}),
        },
    ]:
        with pytest.raises(CandidateValidationError):
            port.rebuild(parent, invalid)

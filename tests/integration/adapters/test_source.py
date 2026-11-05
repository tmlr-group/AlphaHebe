from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe import (
    RunRepository,
    SourceMutation,
    SourceMutationPolicy,
    SourceSelector,
    SourceTree,
    SourceWorkspaceMaterializer,
)


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _workspace(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "source-harness"
    root.mkdir()
    (root / "agent.py").write_text(
        'SYSTEM_PROMPT = "seed"\n\nprint(SYSTEM_PROMPT)\n',
        encoding="utf-8",
    )
    protected = root / "tests"
    protected.mkdir()
    (protected / "test_agent.py").write_text("assert True\n", encoding="utf-8")
    _git(root, "init")
    _git(root, "add", "agent.py", "tests/test_agent.py")
    _git(
        root,
        "-c",
        "user.name=AlphaHebe Test",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-m",
        "fixture",
    )
    return root, _git(root, "rev-parse", "HEAD")


def test_source_symbol_mutation_isolated_persisted_and_executable(tmp_path: Path) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    policy = SourceMutationPolicy(frozenset({selector}))
    materializer = SourceWorkspaceMaterializer(revision, policy)
    parent = materializer.load(root)
    candidate = materializer.materialize(
        parent,
        SourceMutation(
            selector,
            hashlib.sha256(b"seed").hexdigest(),
            "optimized",
        ),
    )
    repository = RunRepository(tmp_path / "history")
    repository.create_run("source-run", {"revision": revision})
    attempt = repository.record_attempt(
        run_id="source-run",
        method_id="source-fixture",
        status="materialized",
        proposal={"path": selector.path, "symbol": selector.symbol},
        idempotency_key="attempt",
    )
    version = repository.commit_artifact(
        run_id="source-run",
        attempt_id=attempt.attempt_id,
        payload=materializer.dump(candidate),
        mutation={"operation": selector.operation, "path": selector.path},
        idempotency_key="version",
    )

    reopened = SourceWorkspaceMaterializer(revision, policy).load(
        RunRepository(repository.root).load_payload(version.version_id)
    )
    exported = materializer.export(reopened, tmp_path / "isolated-run")
    completed = subprocess.run(
        [sys.executable, "-I", str(exported / "agent.py")],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert completed.stdout.strip() == "optimized"
    assert (root / "agent.py").read_text(encoding="utf-8").startswith('SYSTEM_PROMPT = "seed"')
    assert "tests/test_agent.py" not in reopened.files


def test_source_round_trip_preserves_executable_mode(tmp_path: Path) -> None:
    root, _revision = _workspace(tmp_path)
    runner = root / "runner.sh"
    runner.write_text("#!/bin/sh\nprintf 'executable\\n'\n", encoding="utf-8")
    runner.chmod(0o755)
    _git(root, "add", "runner.sh")
    _git(
        root,
        "-c",
        "user.name=AlphaHebe Test",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-m",
        "executable fixture",
    )
    revision = _git(root, "rev-parse", "HEAD")
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )

    loaded = materializer.load(root)
    reopened = materializer.load(materializer.dump(loaded))
    exported = materializer.export(reopened, tmp_path / "executable-export")

    assert reopened.modes["runner.sh"] == "100755"
    assert (exported / "runner.sh").stat().st_mode & 0o111 == 0o111
    completed = subprocess.run(
        [str(exported / "runner.sh")],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.stdout.strip() == "executable"


def test_source_tree_rejects_non_normalized_paths() -> None:
    with pytest.raises(ValueError, match="normalized"):
        SourceTree("0" * 40, {"package//agent.py": b"pass\n"})


def test_source_policy_rejects_protected_mutation() -> None:
    protected = SourceSelector("tests/test_agent.py", "replace_file")

    with pytest.raises(ValueError, match="protected"):
        SourceMutationPolicy(frozenset({protected}))


def test_source_policy_recursively_excludes_protected_and_secret_paths(
    tmp_path: Path,
) -> None:
    root, _revision = _workspace(tmp_path)
    nested_test = root / "tests" / "unit"
    nested_test.mkdir()
    (nested_test / "test_private.py").write_text("PRIVATE = True\n", encoding="utf-8")
    nested_secret = root / "credentials" / "service"
    nested_secret.mkdir(parents=True)
    (nested_secret / "signing.pem").write_text("private\n", encoding="utf-8")
    _git(root, "add", "tests/unit/test_private.py", "credentials/service/signing.pem")
    _git(
        root,
        "-c",
        "user.name=AlphaHebe Test",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-m",
        "nested protected fixtures",
    )
    revision = _git(root, "rev-parse", "HEAD")
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )

    with pytest.raises(ValueError, match="secret-sensitive"):
        materializer.load(root)

    _git(root, "rm", "credentials/service/signing.pem")
    _git(
        root,
        "-c",
        "user.name=AlphaHebe Test",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-m",
        "remove nested secret",
    )
    clean_revision = _git(root, "rev-parse", "HEAD")
    clean_materializer = SourceWorkspaceMaterializer(
        clean_revision,
        SourceMutationPolicy(frozenset({selector})),
    )

    tree = clean_materializer.load(root)
    assert "tests/unit/test_private.py" not in tree.files


def test_source_export_rejects_destination_inside_active_checkout(tmp_path: Path) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )
    tree = materializer.load(root)

    with pytest.raises(ValueError, match="outside active Git worktree"):
        materializer.export(tree, root / "generated-candidate")

    assert not (root / "generated-candidate").exists()


def test_source_materializer_excludes_protected_inputs_and_rejects_secrets(
    tmp_path: Path,
) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )

    tree = materializer.load(root)

    assert "tests/test_agent.py" not in tree.files

    (root / ".env").write_text("API_KEY=private\n", encoding="utf-8")
    _git(root, "add", ".env")
    _git(
        root,
        "-c",
        "user.name=AlphaHebe Test",
        "-c",
        "user.email=alphahebe@example.invalid",
        "commit",
        "-m",
        "secret fixture",
    )
    secret_revision = _git(root, "rev-parse", "HEAD")
    secret_materializer = SourceWorkspaceMaterializer(
        secret_revision,
        SourceMutationPolicy(frozenset({selector})),
    )

    with pytest.raises(ValueError, match="secret-sensitive"):
        secret_materializer.load(root)


def test_source_materializer_rejects_dirty_or_wrong_revision(tmp_path: Path) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )
    (root / "agent.py").write_text('SYSTEM_PROMPT = "dirty"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="clean"):
        materializer.load(root)

    wrong_revision = "0" * 40 if revision != "0" * 40 else "1" * 40
    wrong = SourceWorkspaceMaterializer(
        wrong_revision,
        SourceMutationPolicy(frozenset({selector})),
    )
    with pytest.raises(ValueError, match="pinned revision"):
        wrong.load(root)


def test_source_materializer_reads_the_pinned_tree_not_hidden_worktree_bytes(
    tmp_path: Path,
) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )
    _git(root, "update-index", "--assume-unchanged", "agent.py")
    (root / "agent.py").write_text(
        'SYSTEM_PROMPT = "hidden worktree value"\n',
        encoding="utf-8",
    )

    assert _git(root, "status", "--porcelain", "--untracked-files=all") == ""
    tree = materializer.load(root)
    assert tree.files["agent.py"].startswith(b'SYSTEM_PROMPT = "seed"')


def test_source_materializer_rejects_stale_preimage_and_invalid_python(tmp_path: Path) -> None:
    root, revision = _workspace(tmp_path)
    selector = SourceSelector("agent.py", "replace_string", "SYSTEM_PROMPT")
    materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({selector})),
    )
    parent = materializer.load(root)

    with pytest.raises(ValueError, match="stale"):
        materializer.materialize(
            parent,
            SourceMutation(selector, hashlib.sha256(b"other").hexdigest(), "candidate"),
        )

    file_selector = SourceSelector("agent.py", "replace_file")
    file_materializer = SourceWorkspaceMaterializer(
        revision,
        SourceMutationPolicy(frozenset({file_selector})),
    )
    with pytest.raises(ValueError, match="invalid Python"):
        file_materializer.materialize(
            parent,
            SourceMutation(
                file_selector,
                hashlib.sha256(parent.files["agent.py"]).hexdigest(),
                "def broken(:\n",
            ),
        )

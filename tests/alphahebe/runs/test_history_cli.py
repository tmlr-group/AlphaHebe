"""CLI history operations use the canonical repository without running a target."""

import json

from alphahebe.artifacts import ArtifactPayload
from alphahebe.runs import RunRepository
from alphahebe.runs.operations import _cli


def _seed(repository, text, label, parents=()):
    attempt = repository.record_attempt(
        run_id="demo",
        method_id="fixture",
        status="proposed",
        parent_version_ids=parents,
        idempotency_key=f"{label}:attempt",
    )
    return repository.commit_artifact(
        run_id="demo",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(text.encode(), "prompt", "fixture", "text/plain", "1", "text", "1"),
        parent_version_ids=parents,
        idempotency_key=f"{label}:version",
    )


def test_cli_lists_exact_versions_diffs_exports_and_forks(tmp_path, capsys):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("demo", {"fixture": "public-text"})
    baseline = _seed(repository, "baseline", "baseline")
    child = _seed(repository, "changed", "candidate", (baseline.version_id,))
    prefix = [str(repository.root)]
    assert _cli([*prefix, "history", "demo", "--content"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["baseline_version_id"] == baseline.version_id
    assert result["current_version_id"] == baseline.version_id
    assert len(result["versions"]) == 2
    assert _cli([*prefix, "version", child.version_id]) == 0
    assert json.loads(capsys.readouterr().out)["files"]["payload.bin"]["text"] == "changed"
    assert _cli([*prefix, "diff", baseline.version_id, child.version_id]) == 0
    assert json.loads(capsys.readouterr().out)["payload_changed"] is True
    target = tmp_path / "materialized"
    assert _cli([*prefix, "materialize", baseline.version_id, str(target)]) == 0
    capsys.readouterr()
    assert (target / "payload.bin").read_text() == "baseline"
    assert (
        _cli(
            [
                *prefix,
                "fork",
                baseline.version_id,
                "branch",
                "--reason",
                "try another branch",
                "--key",
                "branch-1",
            ]
        )
        == 0
    )
    forked = json.loads(capsys.readouterr().out)
    assert repository.load_payload(forked["version_id"]).content == b"baseline"
    assert repository.list_executions("branch") == ()


def test_cli_restore_records_switch_and_preserves_original(tmp_path, capsys):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("demo", {})
    baseline = _seed(repository, "baseline", "baseline")
    child = _seed(repository, "changed", "candidate", (baseline.version_id,))
    prefix = [str(repository.root)]
    target = tmp_path / "selected"
    assert _cli([*prefix, "materialize", baseline.version_id, str(target)]) == 0
    capsys.readouterr()
    request = [
        *prefix,
        "restore",
        "demo",
        child.version_id,
        str(target),
        "--expected-version",
        baseline.version_id,
        "--reason",
        "operator choice",
        "--key",
        "switch",
    ]
    assert _cli(request) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "complete"
    assert repository.current_version("demo") == child.version_id
    assert (target / "payload.bin").read_text() == "changed"
    assert _cli(request) == 0
    assert json.loads(capsys.readouterr().out) == receipt
    assert repository.list_executions("demo") == ()

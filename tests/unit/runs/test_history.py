"""Canonical history, condition-scoped scores and append-only artifact choices."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pytest

from alphahebe.artifacts import ArtifactPayload
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.runs import IdempotencyConflict, IntegrityError, RepositoryError, RunRepository
from alphahebe.runs.history import RunHistory, comparison_scope_id


def version(repository, label, parents=(), mutation=None):
    attempt = repository.record_attempt(
        run_id="run",
        method_id="fixture",
        status="proposed",
        parent_version_ids=parents,
        method_candidate_id=label,
        proposal={"rationale": f"constructed {label}"},
        idempotency_key=f"{label}:attempt",
    )
    return repository.commit_artifact(
        run_id="run",
        attempt_id=attempt.attempt_id,
        payload=ArtifactPayload(
            label.encode(),
            "prompt",
            "fixture",
            "text/plain",
            "fixture-text.v1",
            "fixture-text",
            "1",
        ),
        parent_version_ids=parents,
        mutation=mutation,
        idempotency_key=f"{label}:version",
    )


@pytest.fixture
def repository(tmp_path):
    result = RunRepository(tmp_path, protected_access_token="fixture-token")
    result.create_run("run", {"source": "public-constructed-fixture"})
    return result


def measure(repository, artifact, label, *, score=1.0, status="complete", **changes):
    envelope = {
        "authority": "search",
        "candidate_id": label,
        "model": "fixture-model-v1",
        "runtime": "fixture-runtime-v1",
        "dataset": "fixture-public-data-v1",
        "repeat_count": 1,
        "batch": {"split": "train", "example_ids": ["a", "a"]},
    }
    evaluator = changes.pop("actual_evaluator", "fixture-evaluator-v1")
    envelope.update(changes)
    execution = repository.begin_execution(
        run_id="run",
        artifact_version_id=artifact.version_id,
        envelope=envelope,
        idempotency_key=label,
    )
    if status == "failed":
        return repository.finish_execution(execution.execution_id, status="failed", error="fixture")
    evidence = ExecutionEvidence(
        candidate_id=label,
        artifact_digest=artifact.artifact_digest,
        evaluator_digest=evaluator,
        execution_digest=f"fixture-{label}",
        status="complete",
        score=score,
        rewards=tuple(score for _ in envelope["batch"]["example_ids"]),
    )
    reference = repository.store_execution_evidence(execution.execution_id, asdict(evidence))
    refs = (
        {"protected_evidence_ref": reference}
        if envelope["authority"] == "promotion"
        else {"evidence_ref": reference}
    )
    return repository.finish_execution(execution.execution_id, status="complete", **refs)


def select(repository, selected, previous, key, **kwargs):
    return repository.record_selection(
        run_id="run",
        selected_version_id=selected.version_id,
        expected_previous_version_id=previous.version_id if previous else None,
        reason="constructed choice",
        idempotency_key=key,
        **kwargs,
    )


def test_inventory_preserves_unmeasured_rejected_and_multi_parent_versions(repository):
    baseline = version(repository, "baseline")
    first = version(repository, "first", (baseline.version_id,))
    second = version(repository, "second", (baseline.version_id,))
    merged = version(
        repository,
        "merge",
        (first.version_id, second.version_id),
        {"repair_of": first.version_id, "rationale": "repair", "candidate_id": "merge"},
    )
    rejected = repository.record_attempt(
        run_id="run",
        method_id="fixture",
        status="rejected",
        parent_version_ids=(baseline.version_id,),
        proposal={"files": {"bad.py": "invalid("}},
        rejection_reason="candidate_validation_failed",
        idempotency_key="invalid",
    )
    snapshot = RunHistory(repository).inspect("run")
    assert snapshot["baseline_version_id"] == baseline.version_id
    assert snapshot["current_version_id"] == baseline.version_id
    assert len(snapshot["versions"]) == 4 and not snapshot["measurements"]
    item = RunHistory(repository).version(merged.version_id, include_content=False)
    assert item["version"]["parent_version_ids"] == (first.version_id, second.version_id)
    assert item["repair_of"] == first.version_id
    assert rejected.attempt_id in [row["attempt_id"] for row in snapshot["attempts"]]


def test_repeated_scores_are_independent_and_best_is_not_adopted(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    first = measure(repository, baseline, "baseline-score", score=1.0)
    measure(repository, child, "child-first", score=2.0)
    measure(repository, child, "child-second", score=4.0)
    history = RunHistory(repository)
    scope = comparison_scope_id(first.envelope)
    report = history.performance("run", scope=scope)
    assert report["best_version_id"] == child.version_id
    assert report["current_version_id"] == baseline.version_id
    assert report["ranking"][0]["mean_score"] == 3.0
    assert report["ranking"][0]["execution_count"] == 2
    measurements = history.measurements("run", scope=scope)
    assert len(measurements) == 3
    assert measurements[0]["per_task"] == [
        {"occurrence": 0, "task_id": "a", "score": 1.0},
        {"occurrence": 1, "task_id": "a", "score": 1.0},
    ]


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "other"},
        {"dataset": "other"},
        {"runtime": "other"},
        {"repeat_count": 2},
        {"batch": {"split": "train", "example_ids": ["a", "b"]}},
        {"batch": {"split": "train", "example_ids": ["b", "a"]}},
        {"batch": {"split": "selection", "example_ids": ["a", "a"]}},
        {"authority": "promotion"},
    ],
)
def test_conditions_cannot_be_mixed(repository, changed):
    baseline = version(repository, "baseline")
    first = measure(repository, baseline, "first")
    second = measure(repository, baseline, "second", **changed)
    assert comparison_scope_id(first.envelope) != comparison_scope_id(second.envelope)
    assert (
        len(RunHistory(repository).measurements("run", scope=comparison_scope_id(first.envelope)))
        == 1
    )


def test_performance_requires_scope_and_consistent_actual_evaluator(repository):
    baseline = version(repository, "baseline")
    first = measure(repository, baseline, "first")
    measure(repository, baseline, "other", actual_evaluator="changed-evaluator")
    history = RunHistory(repository)
    with pytest.raises(ValueError, match="explicit"):
        history.performance("run", scope="")
    with pytest.raises(IntegrityError, match="evaluator"):
        history.performance("run", scope=comparison_scope_id(first.envelope))


def test_failed_and_pending_results_are_not_zero_or_silently_dropped(repository):
    baseline = version(repository, "baseline")
    first = measure(repository, baseline, "first", score=4.0)
    failed = measure(repository, baseline, "failed", status="failed")
    repository.begin_execution(
        run_id="run",
        artifact_version_id=baseline.version_id,
        envelope={**dict(first.envelope), "candidate_id": "pending"},
        idempotency_key="pending",
    )
    history = RunHistory(repository)
    report = history.performance("run", scope=comparison_scope_id(first.envelope))
    assert report["best_version_id"] is None
    assert report["versions"][0]["mean_score"] is None
    assert report["versions"][0]["status_counts"] == {"complete": 1, "failed": 1, "pending": 1}
    row = next(
        row
        for row in history.measurements("run")
        if row["execution"]["execution_id"] == failed.execution_id
    )
    assert row["score"] is None


def test_private_scores_require_existing_repository_authorization(repository):
    baseline = version(repository, "baseline")
    measured = measure(repository, baseline, "private", authority="promotion", score=3.0)
    history = RunHistory(repository)
    scope = comparison_scope_id(measured.envelope)
    assert history.measurements("run")[0]["evidence_state"] == "protected"
    assert history.performance("run", scope=scope)["best_version_id"] is None
    with pytest.raises(PermissionError):
        history.measurements("run", access_token="wrong")
    report = history.performance("run", scope=scope, access_token="fixture-token")
    assert report["ranking"][0]["mean_score"] == 3.0


def test_evidence_content_mismatch_is_not_ranked(repository):
    baseline = version(repository, "baseline")
    execution = repository.begin_execution(
        run_id="run",
        artifact_version_id=baseline.version_id,
        envelope={"authority": "search", "candidate_id": "bad"},
        idempotency_key="bad",
    )
    reference = repository.store_execution_evidence(
        execution.execution_id,
        {
            "artifact_digest": "different",
            "candidate_id": "bad",
            "status": "complete",
            "score": 1,
        },
    )
    repository.finish_execution(execution.execution_id, status="complete", evidence_ref=reference)
    with pytest.raises(IntegrityError, match="artifact"):
        RunHistory(repository).measurements("run")


def test_payload_corruption_is_reported(repository):
    baseline = version(repository, "baseline")
    digest = hashlib.sha256(b"baseline").hexdigest()
    repository._blobs.path(digest).write_bytes(b"tampered")
    with pytest.raises(IntegrityError):
        RunHistory(repository).version(baseline.version_id, include_content=False)


def test_selection_is_append_only_idempotent_and_compare_and_swap(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    adopted = select(repository, child, baseline, "adopt")
    assert repository.current_version("run") == child.version_id
    restored = select(repository, baseline, child, "restore")
    assert repository.current_version("run") == baseline.version_id
    assert select(repository, child, baseline, "adopt") == adopted
    assert repository.current_version("run") == baseline.version_id
    with pytest.raises(IdempotencyConflict):
        select(repository, baseline, child, "adopt")
    with pytest.raises(RepositoryError, match="changed"):
        select(repository, child, child, "stale")
    failed = select(repository, child, child, "failed", status="failed")
    assert failed["observed_previous_version_id"] == baseline.version_id
    assert repository.current_version("run") == baseline.version_id
    assert repository.list_selections("run") == (adopted, restored, failed)
    reopened = RunRepository(repository.root, protected_access_token="fixture-token")
    assert reopened.list_selections("run") == repository.list_selections("run")


def test_concurrent_choices_cannot_overwrite_each_other(repository):
    baseline = version(repository, "baseline")
    children = [version(repository, label, (baseline.version_id,)) for label in ("one", "two")]

    def choose(child):
        try:
            return select(repository, child, baseline, child.version_id)
        except RepositoryError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(choose, children))
    assert sum(value is not None for value in results) == 1
    assert len(repository.list_selections("run")) == 1


def test_current_choice_orders_promotions_and_manual_restores(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    before = measure(repository, baseline, "before")
    after = measure(repository, child, "after", score=2.0)
    repository.record_promotion(
        run_id="run",
        incumbent_execution_id=before.execution_id,
        candidate_execution_id=after.execution_id,
        selected_version_id=child.version_id,
        outcome="promoted",
        reason="fixture-higher-score",
        idempotency_key="promotion",
    )
    assert repository.current_version("run") == child.version_id
    select(repository, baseline, child, "restore")
    assert repository.current_version("run") == baseline.version_id


def test_exact_content_and_diff_use_portable_payload(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    history = RunHistory(repository)
    assert history.version(baseline.version_id)["files"]["payload.bin"]["text"] == "baseline"
    changed = history.diff(baseline.version_id, child.version_id)
    assert changed["payload_changed"]
    assert changed["changes"][0]["path"] == "payload.bin"
    assert "-baseline" in changed["changes"][0]["diff"]


def test_complete_without_evidence_stays_unverified(repository):
    baseline = version(repository, "baseline")
    pending = repository.begin_execution(
        run_id="run",
        artifact_version_id=baseline.version_id,
        envelope={"authority": "search", "candidate_id": "missing"},
        idempotency_key="missing",
    )
    completed = repository.finish_execution(pending.execution_id, status="complete")
    history = RunHistory(repository)
    rows = history.measurements("run")
    assert rows[0]["score"] is None
    assert rows[0]["evidence_state"] == "unavailable"
    assert (
        history.performance("run", scope=comparison_scope_id(completed.envelope))["best_version_id"]
        is None
    )


def test_stale_or_wrong_content_cannot_be_selected(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    repository._blobs.path(child.artifact_digest).write_bytes(b"changed")
    with pytest.raises(IntegrityError):
        select(repository, child, baseline, "corrupt")
    assert repository.current_version("run") == baseline.version_id
    assert not repository.list_selections("run")


def test_missing_evaluator_identity_never_becomes_a_verified_best(repository):
    baseline = version(repository, "baseline")
    measured = measure(repository, baseline, "unknown-evaluator", actual_evaluator=None)
    result = RunHistory(repository).performance("run", scope=comparison_scope_id(measured.envelope))
    assert not result["ranking"]
    assert result["versions"][0]["ineligible_reason"]


def test_inventory_is_json_serializable(repository):
    baseline = version(repository, "baseline")
    measure(repository, baseline, "score")
    import json

    json.dumps(RunHistory(repository).inspect("run", include_content=True), allow_nan=False)


def test_latest_admission_state_is_derived_from_canonical_attempts(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    for state, admitted, status in [
        ("proposed", False, "proposed"),
        ("evaluated", False, "rejected"),
    ]:
        repository.record_attempt(
            run_id="run",
            method_id="candidate-state",
            status=status,
            parent_version_ids=(baseline.version_id,),
            proposal={
                "candidate_id": "child",
                "version_id": child.version_id,
                "state": state,
                "admitted": admitted,
            },
            rejection_reason="score_rule" if status == "rejected" else None,
            idempotency_key=f"state:{state}",
        )
    snapshot = RunHistory(repository).version(child.version_id, include_content=False)
    assert snapshot["search_state"]["state"] == "evaluated"
    assert snapshot["search_state"]["admitted"] is False
    assert len(snapshot["state_history"]) == 2
    assert not snapshot["is_current"]


def test_performance_direction_is_explicit(repository):
    baseline = version(repository, "baseline")
    child = version(repository, "child", (baseline.version_id,))
    first = measure(repository, baseline, "first", score=0.2)
    measure(repository, child, "second", score=0.8)
    history = RunHistory(repository)
    scope = comparison_scope_id(first.envelope)
    assert history.performance("run", scope=scope)["best_version_id"] == child.version_id
    assert (
        history.performance("run", scope=scope, direction="minimize")["best_version_id"]
        == baseline.version_id
    )
    with pytest.raises(ValueError, match="direction"):
        history.performance("run", scope=scope, direction="unknown")


def test_source_mode_only_changes_are_visible(repository):
    from alphahebe.integrations.bindings.source import (
        SourceMutationPolicy,
        SourceSelector,
        SourceTree,
        SourceWorkspaceMaterializer,
    )

    materializer = SourceWorkspaceMaterializer(
        "0" * 40, SourceMutationPolicy(frozenset({SourceSelector("agent.py", "replace_file")}))
    )
    versions = []
    for label, mode in (("plain", "100644"), ("executable", "100755")):
        attempt = repository.record_attempt(
            run_id="run",
            method_id="fixture",
            status="proposed",
            idempotency_key=label,
        )
        versions.append(
            repository.commit_artifact(
                run_id="run",
                attempt_id=attempt.attempt_id,
                payload=materializer.dump(
                    SourceTree(
                        "0" * 40,
                        {"agent.py": b"print(1)\n"},
                        {"agent.py": mode},
                    )
                ),
                idempotency_key=label,
            )
        )
    history = RunHistory(repository)
    change = history.diff(versions[0].version_id, versions[1].version_id)["changes"][0]
    assert change["before_mode"] == 0o644 and change["after_mode"] == 0o755
    assert history.version(versions[1].version_id)["files"]["agent.py"]["mode"] == 0o755


@pytest.mark.parametrize("score", [1e308, -1e308])
def test_finite_repeated_scores_have_finite_json_serializable_mean(repository, score):
    artifact = version(repository, "large-finite")
    first = measure(repository, artifact, "first", score=score)
    measure(repository, artifact, "second", score=score)
    report = RunHistory(repository).performance("run", scope=comparison_scope_id(first.envelope))
    assert report["ranking"][0]["mean_score"] == score
    json.dumps(report, allow_nan=False)

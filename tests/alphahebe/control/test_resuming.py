"""Linked replay history must not replace original optimization dispatches."""

import pytest

from alphahebe import ExecutionEvidence, RunRepository
from alphahebe.control.recording import RepositoryEvidenceCollector
from alphahebe.control.resuming import JournalEvidenceCollector
from alphahebe.runs.search_journal import SearchJournal
from tests.alphahebe.control.test_recording import _seed


@pytest.mark.parametrize("authority", ["search", "promotion"])
@pytest.mark.parametrize("replay_status", ["pending", "complete", "failed"])
def test_resume_reuses_original_evidence_after_linked_replay(tmp_path, authority, replay_status):
    repository = RunRepository(tmp_path / "history", protected_access_token="fixture-access")
    version = _seed(repository)
    calls = []

    class Collector:
        def collect(self, version, candidate_id):
            calls.append(candidate_id)
            return ExecutionEvidence(
                candidate_id, "complete", artifact_digest=version.artifact_digest, score=1
            )

    recorded = RepositoryEvidenceCollector(
        Collector(), repository, run_id="run-1", authority=authority, envelope={"fixture": True}
    )
    path = tmp_path / "calls.json"

    def collector(resume=False):
        return JournalEvidenceCollector(
            recorded,
            SearchJournal(path, {}, resume=resume),
            repository,
            "run-1",
            authority,
            access_token="fixture-access" if authority == "promotion" else None,
        )

    first = collector()
    expected = first.collect(version, "candidate")
    original_id = first.execution_id_for("candidate")
    original = repository.get_execution(original_id)
    saved = path.read_bytes()
    replay = repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=original.envelope,
        replay_of_execution_id=original_id,
        idempotency_key="replay",
    )
    if replay_status != "pending":
        repository.finish_execution(
            replay.execution_id,
            status=replay_status,
            error="fixture replay failed" if replay_status == "failed" else None,
        )
    resumed = collector(True)
    assert resumed.collect(version, "candidate") == expected
    assert resumed.execution_id_for("candidate") == original_id
    assert calls == ["candidate"]
    assert path.read_bytes() == saved
    assert repository.get_execution(replay.execution_id).status == replay_status

    # Filtering replays must not hide two genuinely competing original dispatches.
    repository.begin_execution(
        run_id="run-1",
        artifact_version_id=version.version_id,
        envelope=original.envelope,
        idempotency_key="duplicate-original",
    )
    with pytest.raises(ValueError, match="exactly one recorded execution"):
        collector(True).collect(version, "candidate")

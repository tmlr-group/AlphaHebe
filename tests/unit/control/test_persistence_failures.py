"""Only storage faults abort a decision; provider failures remain measured failures."""

import json
import sqlite3
from pathlib import Path

import pytest

from alphahebe import ExecutionEvidence, RunRepository
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.runs import RunPersistenceError
from alphahebe.runs.search_journal import SearchJournal
from tests.unit.control.test_controller import _Adapter, _run
from tests.unit.control.test_recording import _seed


def _recorded(tmp_path, *, failure=None):
    repository = RunRepository(tmp_path / "history", protected_access_token="test-access")
    version = _seed(repository)
    calls = []

    class Provider:
        def collect(self, version, candidate_id):
            calls.append(candidate_id)
            if failure is not None:
                raise failure
            return ExecutionEvidence(
                candidate_id, "complete", artifact_digest=version.artifact_digest, score=1
            )

    recorded = RepositoryEvidenceCollector(
        Provider(), repository, run_id="run-1", authority="promotion", envelope={}
    )
    return repository, version, calls, recorded


@pytest.mark.parametrize(
    "operation", ["reserve_execution", "store_execution_evidence", "finish_execution"]
)
@pytest.mark.parametrize("error_type", [OSError, sqlite3.OperationalError])
def test_canonical_storage_faults_are_typed_without_repeating_provider(
    tmp_path, monkeypatch, operation, error_type
):
    repository, version, calls, recorded = _recorded(tmp_path)

    def unavailable(*args, **kwargs):
        raise error_type("owned storage unavailable")

    monkeypatch.setattr(repository, operation, unavailable)
    with pytest.raises(RunPersistenceError, match="owned storage unavailable") as error:
        recorded.collect(version, "candidate")
    assert isinstance(error.value.__cause__, error_type)
    assert calls == ([] if operation == "reserve_execution" else ["candidate"])
    assert not repository.list_selections("run-1")


def test_provider_oserror_keeps_its_type_and_failed_execution(tmp_path):
    failure = OSError("provider unavailable")
    repository, version, calls, recorded = _recorded(tmp_path, failure=failure)
    with pytest.raises(OSError) as error:
        recorded.collect(version, "candidate")
    assert error.value is failure
    assert not isinstance(error.value, RunPersistenceError)
    assert calls == ["candidate"]
    assert repository.list_executions("run-1")[0].status == "failed"
    result = _run(_Adapter({"incumbent": 0.5, "candidate": failure}))
    assert result.reason == "candidate_failed"


def test_controller_propagates_typed_persistence_fault_instead_of_deciding():
    with pytest.raises(RunPersistenceError, match="journal disk full"):
        _run(_Adapter({"incumbent": 0.5, "candidate": RunPersistenceError("journal disk full")}))


@pytest.mark.parametrize("destination", ["journal", "receipt"])
def test_write_fault_preserves_terminal_evidence_and_never_reexecutes(
    tmp_path, monkeypatch, destination
):
    from alphahebe._internal import json_file

    repository, version, calls, recorded = _recorded(tmp_path)
    path = tmp_path / "calls.json"

    def collector(resume=False):
        return JournalEvidenceCollector(
            recorded,
            SearchJournal(path, {"test": "persistence"}, resume=resume),
            repository,
            "run-1",
            "promotion",
            access_token="test-access",
        )

    first = collector()
    replace = json_file.os.replace

    def fail_replace(source, target):
        source, target = Path(source), Path(target)
        if destination == "receipt" and target.parent.name == "calls-receipts":
            raise OSError("receipt disk full")
        if destination == "journal" and target == path:
            state = json.loads(source.read_text())["state"]
            if state["calls"] and state["calls"][-1]["status"] == "complete":
                raise OSError("journal disk full")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(json_file.os, "replace", fail_replace)
        with pytest.raises(RunPersistenceError, match="disk full"):
            first.collect(version, "candidate")
    assert calls == ["candidate"]
    execution = repository.list_executions("run-1")[0]
    assert execution.status == "complete"
    assert (
        repository.load_execution_evidence(execution.execution_id, access_token="test-access")[
            "score"
        ]
        == 1
    )
    assert json.loads(path.read_text())["state"]["calls"][0]["status"] == "pending"
    resumed = collector(True)
    if destination == "journal":
        assert resumed.collect(version, "candidate").score == 1
        resumed.journal.finish()
    else:
        with pytest.raises(RuntimeError, match="unresolved; refusing"):
            resumed.collect(version, "candidate")
    assert calls == ["candidate"]
    assert len(repository.list_executions("run-1")) == 1

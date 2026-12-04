"""Real artifact storage and measurements at the worker publication boundary."""

import json
from types import SimpleNamespace

import pytest

from alphahebe.runs import RunRepository
from alphahebe.runs.provenance import implementation_identity
from alphahebe.workflows.numeric._internal import publication
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import configuration_adapter


@pytest.fixture
def boundary(tmp_path):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("campaign", {})
    adapter = configuration_adapter(repository, "campaign")
    parent = adapter.seed({"name": "numeric-demo", "version": "1", "config": {"x": 0}})
    output = tmp_path / "output"
    output.mkdir()
    selected = {"name": "numeric-demo", "version": "1", "config": {"x": 2}}
    (output / "selected.json").write_text(
        json.dumps({"agent.json": adapter.serialize_artifact(selected)})
    )
    (output / "result.json").write_text(
        json.dumps({"run_id": "job", "artifact_digest": adapter.candidate_digest(selected)})
    )
    identity = implementation_identity()
    repository.reserve_job(
        job_id="job",
        run_id="campaign",
        request_digest="a" * 64,
        plan_digest="b" * 64,
        inputs={"parent_version_id": parent.version_id},
        implementation=identity,
    )
    repository.record_job_dispatch("job", "dispatch", implementation=identity)
    return repository, repository.get_job("job"), SimpleNamespace(run={"output": output})


def state(config):
    return json.loads((config.run["output"] / "private/publication.json").read_text())["state"]


def test_publication_loads_committed_versions_and_never_reexecutes(boundary, monkeypatch):
    repository, job, config = boundary
    publication.publish_and_measure(repository, job, config)
    saved = state(config)
    assert [row["request"]["operation"] for row in saved["calls"]] == [
        "publish",
        "measure",
        "measure",
    ]
    assert all(row["status"] == "complete" for row in saved["calls"])
    assert saved["terminal"]["outcome"] == "improved"
    parent, selected = saved["terminal"]["parent"], saved["terminal"]["selected"]
    assert parent["result"]["score"] == 14 and selected["result"]["score"] == 10
    version = repository.get_version(selected["version_id"])
    assert version.parent_version_ids == (parent["version_id"],)
    assert configuration_adapter(repository, job.run_id).read_config(version)["config"] == {"x": 2}
    monkeypatch.setattr(publication, "executor", lambda: pytest.fail("repeated measurement"))
    with pytest.raises(FileExistsError):
        publication.publish_and_measure(repository, job, config)
    assert state(config) == saved
    assert len(repository.list_versions(job.run_id)) == 2


def test_second_measurement_failure_preserves_first_and_pending_dispatch(boundary, monkeypatch):
    repository, job, config = boundary
    actual = publication.executor()
    calls = []

    def measure(candidate, *args, **kwargs):
        calls.append(candidate)
        if len(calls) == 2:
            raise OSError("selected measurement fixture failure")
        return actual(candidate, *args, **kwargs)

    monkeypatch.setattr(publication, "executor", lambda: measure)
    with pytest.raises(OSError, match="selected measurement"):
        publication.publish_and_measure(repository, job, config)
    saved = state(config)
    assert [row["status"] for row in saved["calls"]] == ["complete", "complete", "pending"]
    assert saved["calls"][1]["result"]["score"] == 14
    assert "terminal" not in saved
    with pytest.raises(FileExistsError):
        publication.publish_and_measure(repository, job, config)
    assert len(calls) == 2 and state(config) == saved


@pytest.mark.parametrize("defect", ["digest", "foreign-shape"])
def test_invalid_selection_refuses_before_publication_or_measurement(boundary, monkeypatch, defect):
    repository, job, config = boundary
    output = config.run["output"]
    if defect == "digest":
        (output / "result.json").write_text('{"run_id":"job","artifact_digest":"wrong"}')
    else:
        (output / "selected.json").write_text(
            json.dumps(
                {
                    "agent.json": json.dumps(
                        {"name": "numeric-demo", "version": "1", "config": {"x": "2"}}
                    )
                }
            )
        )
    monkeypatch.setattr(publication, "executor", lambda: pytest.fail("invalid measurement"))
    with pytest.raises(ValueError):
        publication.publish_and_measure(repository, job, config)
    assert len(repository.list_versions(job.run_id)) == 1
    assert not (output / "private/publication.json").exists()


def test_reconcile_without_ack_cannot_steal_starting_worker_lease(tmp_path, monkeypatch):
    from alphahebe.workflows.numeric import jobs as module

    repository = RunRepository(tmp_path / "history")
    repository.create_run("run", {})
    jobs = NumericJobs(repository, tmp_path / "jobs")
    identity = implementation_identity()
    repository.reserve_job(
        job_id="job",
        run_id="run",
        request_digest="a" * 64,
        plan_digest="b" * 64,
        inputs={"directory": str(jobs._directory("job"))},
        implementation=identity,
    )
    repository.record_job_dispatch("job", "original", implementation=identity)
    monkeypatch.setattr(
        module,
        "FileLease",
        SimpleNamespace(
            acquire=lambda *a, **kw: pytest.fail("read acquired the starting worker's lease")
        ),
    )
    result = jobs.reconcile("job")
    assert result.state == "uncertain" and not result.cleanup_confirmed
    # The original admitted worker can still finish; the reader never gains a
    # new dispatch identity or authority to repeat the operation.
    repository.finish_job(
        "job",
        dispatch_id="original",
        state="succeeded",
        receipt={"original": True},
        cleanup_confirmed=True,
    )
    assert jobs.status("job").state == "succeeded"

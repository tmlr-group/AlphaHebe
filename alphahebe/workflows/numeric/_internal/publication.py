"""Worker-owned publication and fresh loaded-version measurement for numeric jobs."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from alphacore.storage import read_bytes

from alphahebe.runs.search_journal import SearchJournal
from alphahebe.workflows.numeric.objective import configuration_adapter, executor


def _validate_numeric(candidate):
    if (
        candidate["name"] != "numeric-demo"
        or candidate["version"] != "1"
        or set(candidate["config"]) != {"x"}
        or type(candidate["config"]["x"]) not in (int, float)
        or not math.isfinite(candidate["config"]["x"])
    ):
        raise ValueError("configuration does not belong to the admitted numeric capability")


def parent_configuration(repository, run_id, version_id):
    version = repository.get_version(version_id)
    candidate = configuration_adapter(repository, run_id).read_config(version)
    _validate_numeric(candidate)
    return version, candidate


def publish_and_measure(repository, job, config):
    """Dispatch once from the original worker; a pending journal forbids retry."""
    parent_id = job.inputs["parent_version_id"]
    if parent_id is None:
        return
    adapter = configuration_adapter(repository, job.run_id)
    parent, original = parent_configuration(repository, job.run_id, parent_id)
    output = Path(config.run["output"])
    exported = json.loads(read_bytes(output, "selected.json", limit=16 * 1024 * 1024))
    if set(exported) != {"agent.json"}:
        raise ValueError("numeric selected export must contain agent.json")
    selected = adapter.deserialize_artifact(exported["agent.json"])
    adapter.validate_candidate(original, selected, adapter.policy)
    _validate_numeric(selected)
    selected_digest = adapter.candidate_digest(selected)
    result = json.loads(read_bytes(output, "result.json", limit=16 * 1024 * 1024))
    if result["artifact_digest"] != selected_digest or result["run_id"] != job.job_id:
        raise ValueError("numeric publication differs from the completed pipeline selection")
    identity = {
        "schema": "alphahebe.numeric-publication.v1",
        "job_id": job.job_id,
        "dispatch_id": job.dispatch_id,
        "run_id": job.run_id,
        "implementation": asdict(job)["implementation"],
    }
    journal = SearchJournal(output / "private/publication.json", identity)
    request = {
        "operation": "publish",
        "parent_version_id": parent_id,
        "selected_digest": selected_digest,
    }

    def publish():
        version = (
            parent
            if selected == original
            else adapter.materialize_workflow(
                parent, selected, f"numeric-job:{job.job_id}:selected"
            )
        )
        return {"version_id": version.version_id, "artifact_digest": version.artifact_digest}

    published = journal.call(request, publish)
    version = repository.get_version(published["version_id"])
    measure = executor()
    rows = {}
    for role, artifact in (("parent", parent), ("selected", version)):
        request = {
            "operation": "measure",
            "role": role,
            "version_id": artifact.version_id,
            "artifact_digest": artifact.artifact_digest,
        }

        def execute(artifact=artifact, role=role):
            # Load committed bytes for each actual execution. A completed
            # parent measurement survives even if the selected execution fails.
            loaded = adapter.read_config(artifact)
            return measure(
                loaded,
                {"target": 2},
                execution_id=f"{job.job_id}/publication/{role}",
                timeout_s=30,
            )

        rows[role] = {
            "version_id": artifact.version_id,
            "artifact_digest": artifact.artifact_digest,
            "result": journal.call(request, execute),
        }
    journal.complete(
        {
            **rows,
            "outcome": "improved"
            if rows["selected"]["result"]["score"] < rows["parent"]["result"]["score"]
            else "no_improvement",
        }
    )

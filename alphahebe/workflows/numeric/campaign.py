"""One explicitly admitted numeric campaign composed from existing authorities."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit

from alphacore.storage import FileLease

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.improver.local import LocalImproverRuntime
from alphahebe.integrations.improver.pi import PiSdkRuntime
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig, ChatOptimizerSession
from alphahebe.optimization.control.improvement.contracts import (
    ExecutionReference,
    ImprovementBudget,
    Observation,
    TrajectoryReference,
)
from alphahebe.optimization.control.improvement.tools import ImproverToolBackend
from alphahebe.runs import RunRepository
from alphahebe.runs.jobs import TERMINAL_JOB_STATES
from alphahebe.runs.provenance import implementation_identity
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.workflows.improvement import ImproverCampaign
from alphahebe.workflows.numeric._internal.publication import parent_configuration
from alphahebe.workflows.numeric.adaptive import NumericImprovementJobs
from alphahebe.workflows.numeric.jobs import NumericJobs
from alphahebe.workflows.numeric.objective import executor, fixed_recipe


def parse_campaign_config(value, *, base_dir=None):
    """Compile the existing numeric capability without opening history or models."""
    from alphahebe.workflows.fixed.config import _block, _json_data, _optimizer_model, _path, _text

    data = _json_data(copy.deepcopy(value), "campaign")
    keys = {
        "repository",
        "run_id",
        "parent_version_id",
        "optimizer",
        "decision",
        "budget",
        "max_turns",
    }
    _block(data, "campaign", keys, keys - {"max_turns"})
    base = Path(base_dir or ".").resolve()
    data["repository"] = _path(data["repository"], "campaign.repository", base)
    for name in ("run_id", "parent_version_id"):
        _text(data[name], "campaign." + name)
    data.setdefault("max_turns", 1)
    if type(data["max_turns"]) is not int or data["max_turns"] != 1:
        raise ValueError("The numeric campaign admits one decision session; max_turns must be 1")
    for name in ("optimizer", "decision"):
        data[name] = _optimizer_model(data[name], "campaign." + name, base)
    data["budget"] = asdict(ImprovementBudget(**data["budget"]))
    optimizer = _model(data["optimizer"])
    decision = _model(data["decision"])
    _validate_numeric_campaign(
        optimizer, decision, ImprovementBudget(**data["budget"]), data["max_turns"]
    )
    return data


def _model(value):
    value = dict(value)
    if value.get("runtime") == "bounded-chat":
        return ChatOptimizerConfig(**value)
    for key in ("sdk_path", "codex_auth_file"):
        if value.get(key) is not None:
            value[key] = Path(value[key])
    return PiOptimizerConfig(**value)


def run_campaign(config, *, output):
    """Dispatch only the already supported numeric campaign capability."""
    data = parse_campaign_config(config)
    repository = Path(data["repository"])
    if not (repository / "run.sqlite3").is_file():
        raise FileNotFoundError("Campaign repository must be an existing run history")
    return run_numeric_campaign(
        RunRepository(repository),
        data["run_id"],
        data["parent_version_id"],
        optimizer=_model(data["optimizer"]),
        decision=_model(data["decision"]),
        budget=ImprovementBudget(**data["budget"]),
        max_turns=data["max_turns"],
        output=Path(output),
    )


def _validate_numeric_campaign(optimizer, decision, budget, max_turns):
    if type(max_turns) is not int or max_turns != 1:
        raise ValueError("The numeric campaign admits one decision session; max_turns must be 1")
    if not isinstance(budget, ImprovementBudget) or budget.target_measurements < 1:
        raise ValueError("Numeric campaign budget must cover its initial measurement")
    if budget.training_steps != 0:
        raise ValueError("Numeric campaigns cannot admit training")
    if (
        not decision.base_url
        or urlsplit(decision.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}
        or (
            not isinstance(decision, ChatOptimizerConfig)
            and (
                decision.codex_auth_file is not None
                or decision.http_proxy is not None
                or not decision.isolate_process_group
            )
        )
        or decision.timeout_seconds is None
        or decision.timeout_seconds > 600
    ):
        raise ValueError("Numeric decision sessions require an owned bounded local runtime")
    fixed_recipe(optimizer, output=Path("CAPABILITY_CHECK"), run_id="capability-check")


class _Observations:
    def __init__(self, repository, run_id, parent, baseline, baseline_path, jobs):
        self.repository, self.run_id, self.parent = repository, run_id, parent
        self.baseline, self.baseline_path, self.jobs = baseline, baseline_path, jobs
        self.backend = None

    def observation(self):
        version_id = self.backend.incumbent_version or self.parent.version_id
        version, _ = parent_configuration(self.repository, self.run_id, version_id)
        measured, location = self.baseline, self.baseline_path
        if version_id != self.parent.version_id:
            # Incumbent authority belongs to the backend's measured promotion,
            # not to whichever worker happens to have the newest result.
            for entry in reversed(self.backend.entries()):
                payload = entry.payload
                if (
                    entry.kind == "status_served"
                    and payload.get("effective_version_id") == version_id
                ):
                    job = self.repository.get_job(payload["job_id"])
                    selected = self.jobs.result(job.job_id)["publication"]["selected"]
                    if selected["version_id"] != version_id:
                        raise RuntimeError("Promoted numeric version differs from its receipt")
                    measured = selected["result"]
                    location = Path(job.inputs["directory"]) / "execution/private/publication.json"
                    break
            else:
                raise RuntimeError("Promoted numeric version lacks its owned measurement receipt")
        return Observation(
            run_id=self.run_id,
            target_version_id=version.version_id,
            target_kind="harness_config",
            valid=True,
            permitted_measurements=("objective",),
            measured={"objective": measured["score"]},
            executions=(
                ExecutionReference(measured["evidence"]["execution_id"], "measurement", "complete"),
            ),
            trajectories=(TrajectoryReference(str(location), "application/json", True),),
        )


def _drain(backend, jobs, *, timeout=20):
    """Cancel/drain only IDs admitted by this campaign; uncertainty stays explicit."""
    ids = dict.fromkeys(
        entry.payload["job_id"]
        for entry in backend.entries()
        if entry.kind in {"submission_intent", "submission_accepted"}
    )
    deadline = time.monotonic() + timeout
    records = {}
    # Request cancellation for every admitted live job before waiting for any
    # one worker. A damaged record must not skip cleanup of unrelated owners.
    for job_id in ids:
        try:
            record = jobs.status(job_id)
            if record.state not in TERMINAL_JOB_STATES:
                record = jobs.cancel(job_id)
            records[job_id] = asdict(record)
        except Exception as error:
            records[job_id] = {
                "job_id": job_id,
                "cleanup_confirmed": False,
                "error": f"{type(error).__name__}: {error}",
            }
    for job_id in ids:
        try:
            while (
                "state" in records[job_id]
                and records[job_id]["state"] not in TERMINAL_JOB_STATES
                and time.monotonic() < deadline
            ):
                record = jobs.status(job_id)
                records[job_id] = asdict(record)
                if record.state in TERMINAL_JOB_STATES:
                    break
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        except Exception as error:
            records[job_id]["cleanup_confirmed"] = False
            records[job_id]["error"] = f"{type(error).__name__}: {error}"
    return list(records.values())


def run_numeric_campaign(
    repository,
    run_id: str,
    parent_version_id: str,
    *,
    optimizer,
    decision,
    output: Path,
    budget: ImprovementBudget,
    max_turns: int = 1,
    _optimizer_session_factory=None,
    _decision_session=None,
):
    """Measure once, let one model session choose real tools, then drain owned jobs.

    A fresh output directory is mandatory. Existing records support explicit
    reading and job reconciliation; this entry never continues an optimizer.
    The initial loaded-version measurement consumes one target-measurement unit.
    The outer decision session is recorded separately from each job's optimizer
    session and job ledger. Model request caps belong to the selected transport
    profile; this function does not claim a tokenizer-independent request cap.
    """
    _validate_numeric_campaign(optimizer, decision, budget, max_turns)
    parent, candidate = parent_configuration(repository, run_id, parent_version_id)
    output = Path(output).resolve()
    fixed_recipe(optimizer, output=output / "capability-check", run_id=run_id)
    if isinstance(decision, ChatOptimizerConfig):
        session = (
            _decision_session
            if _decision_session is not None
            else ChatOptimizerSession(
                decision,
                state_path=output / "decision-budget.json",
                scope=digest(dict(run_id=run_id, parent=parent.version_id, output=str(output))),
            )
        )
        runtime = LocalImproverRuntime(
            session,
            output / "decision.json",
            timeout_seconds=decision.timeout_seconds,
            status_wait_seconds=600,
        )
    else:
        runtime = PiSdkRuntime(
            decision, output / "decision.json", status_wait_seconds=600, _session=_decision_session
        )
    runtime.validate_campaign_deadline()
    identity = {
        "schema": "alphahebe.numeric-campaign.v1",
        "run_id": run_id,
        "parent_version_id": parent.version_id,
        "parent_digest": parent.artifact_digest,
        "implementation": implementation_identity(),
        "budget": asdict(budget),
        "max_turns": max_turns,
    }
    lock = repository.root / "numeric-campaign-owners" / (digest(run_id) + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLease.acquire(lock):
        output.mkdir(parents=True, exist_ok=False)
        jobs = NumericJobs(repository, output / "jobs")
        store = NumericImprovementJobs(jobs, optimizer, _session_factory=_optimizer_session_factory)
        journal = SearchJournal(output / "campaign.json", identity)
        deadline = time.time() + budget.wall_seconds
        baseline = journal.call(
            {"operation": "initial_measurement", "version_id": parent.version_id},
            lambda: executor()(
                candidate,
                {"target": 2},
                execution_id=run_id + "/initial",
                timeout_s=min(30, budget.wall_seconds),
            ),
        )
        observations = _Observations(repository, run_id, parent, baseline, journal.path, jobs)
        backend = ImproverToolBackend(
            run_id,
            observations,
            store,
            store,
            output / "tools",
            replace(budget, target_measurements=budget.target_measurements - 1),
        )
        observations.backend = backend
        backend.bind_campaign(max_turns, deadline=deadline)
        campaign = ImproverCampaign(backend, runtime, max_turns=max_turns)
        failure = None
        try:
            state = journal.call({"operation": "decision"}, lambda: asdict(campaign.run()))
            if state["errors"]:
                raise RuntimeError("Numeric decision session failed; inspect its retained journal")
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                cleanup = _drain(backend, jobs)
                write_json(output / "cleanup.json", {"jobs": cleanup})
                if any(not row["cleanup_confirmed"] for row in cleanup):
                    raise RuntimeError("Numeric campaign has an unresolved owned job")
            except BaseException as error:
                if failure is None:
                    raise
                if hasattr(failure, "add_note"):
                    failure.add_note(f"Numeric campaign cleanup also failed: {error}")
        final_observation = observations.observation()
        result = {
            "state": state,
            "observation": {
                **asdict(final_observation),
                "measured": dict(final_observation.measured),
            },
            "initial_measurements": 1,
            "decision_session_limit": 1,
            "job_budget_remaining": backend.budget_snapshot(),
            "jobs": cleanup,
            "scope": "One numeric capability; no model training or optimizer continuation.",
        }
        journal.complete(result)
        return result


def read_numeric_campaign(output: Path):
    """Verify and inspect retained state without models, measurements or job dispatch."""
    saved = json.loads((Path(output) / "campaign.json").read_text())
    if digest(saved["state"]) != saved["digest"]:
        raise ValueError("Numeric campaign journal digest mismatch")
    return saved["state"]

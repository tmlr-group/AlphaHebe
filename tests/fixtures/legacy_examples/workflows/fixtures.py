"""Controlled execution fixtures for improver agent development and tests.

These fixtures are the deterministic stand-ins for B's integration: the
observation adapter, the method catalog and the job store all implement the
same ports the live Diana/Apollo bindings will. Results produced against
them are fixture results and must be labeled as such; they do not replace
live acceptance.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from alphahebe.optimization.lifecycle.admission import ToolError
from alphahebe.optimization.lifecycle.contracts.improvement import (
    ImprovementJob,
    ImprovementPlan,
    JobUsage,
    MethodCapability,
    MethodPrerequisite,
    Observation,
)
from alphahebe.optimization.lifecycle.contracts.runtime import ToolClient, TurnResult


@dataclass
class FixtureObservationSource:
    """Serves scheduled observations; the last entry repeats."""

    _observations: tuple[Observation, ...]

    def __init__(self, *observations: Observation) -> None:
        self._observations = observations
        self._cycle = itertools.cycle(observations)

    def observation(self) -> Observation:
        return next(self._cycle)


@dataclass
class FixtureCatalog:
    _capabilities: tuple[MethodCapability, ...]

    def __init__(self, *capabilities: MethodCapability) -> None:
        self._capabilities = capabilities

    def capabilities(self) -> tuple[MethodCapability, ...]:
        return self._capabilities


@dataclass(frozen=True)
class ScriptedJob:
    """One fixture job outcome, applied when the first status poll arrives."""

    outcome: str = "no_improvement"
    failure_kind: str | None = None
    error: str | None = None
    effective_version_id: str = "version-fixture-candidate"
    training_steps: int = 4
    status_error: str | None = None


class FixtureJobStore:
    """Implements the job-store port with scripted terminal outcomes.

    ``status``/``cancel`` with an unknown id resolve to the single existing
    job when there is exactly one, so scripted turns do not need to predict
    digest-derived job ids. ``status_error`` fails every status call while
    set (the tool-failure scenario).
    """

    supports_job_deadline = True

    def __init__(self, *script: ScriptedJob, status_error: str | None = None) -> None:
        self.script = script
        self.status_error = status_error
        self.jobs: dict[str, ImprovementJob] = {}
        self._scripts: dict[str, ScriptedJob] = {}
        self._sequence = itertools.count()

    def submit(self, plan: ImprovementPlan, job_id: str, run_id: str) -> ImprovementJob:
        if job_id in self.jobs:
            return self.jobs[job_id]
        job = ImprovementJob(
            job_id=job_id,
            plan_digest=plan.digest,
            status="running",
            request_digest=plan.request_digest,
            effective_configuration=dict(plan.configuration),
            run_id=run_id,
            submitted_at="2026-09-15T00:00:00+00:00",
        )
        self.jobs[job_id] = job
        if self.script:
            self._scripts[job_id] = self.script[next(self._sequence) % len(self.script)]
        else:
            self._scripts[job_id] = ScriptedJob()
        return job

    def _resolve(self, job_id: str) -> ImprovementJob:
        job = self.jobs.get(job_id)
        if job is None and len(self.jobs) == 1:
            job = next(iter(self.jobs.values()))
        if job is None and re.fullmatch(r"job-[0-9]+", job_id):
            # Scripted turns cannot predict digest-derived ids; an ordinal id
            # resolves to the Nth submitted job (insertion order).
            index = int(job_id.rsplit("-", 1)[-1]) - 1
            if 0 <= index < len(self.jobs):
                job = list(self.jobs.values())[index]
        if job is None:
            # A requested id that prefixes exactly one existing job resolves
            # to it.
            matches = [item for key, item in self.jobs.items() if key.startswith(job_id)]
            if len(matches) == 1:
                job = matches[0]
        if job is None:
            raise ToolError("unknown_job", f"job {job_id!r} does not exist")
        return job

    def status(self, job_id: str) -> ImprovementJob:
        if self.status_error is not None:
            raise ToolError("tool_failure", self.status_error)
        job = self._resolve(job_id)
        scripted = self._scripts[job.job_id]
        if job.status == "running":
            job = self._finish(job, scripted)
            self.jobs[job.job_id] = job
        return job

    def cancel(self, job_id: str) -> ImprovementJob:
        job = self._resolve(job_id)
        if job.status == "running":
            cancelled = ImprovementJob(
                job_id=job.job_id,
                plan_digest=job.plan_digest,
                status="cancelled",
                request_digest=job.request_digest,
                run_id=job.run_id,
                submitted_at=job.submitted_at,
            )
            self.jobs[job_id] = cancelled
            return cancelled
        return job

    def _finish(self, job: ImprovementJob, scripted: ScriptedJob) -> ImprovementJob:
        if scripted.outcome in {"improved", "no_improvement", "inconclusive"}:
            measured = scripted.outcome != "inconclusive"
            return ImprovementJob(
                job_id=job.job_id,
                plan_digest=job.plan_digest,
                status="succeeded",
                request_digest=job.request_digest,
                effective_version_id=scripted.effective_version_id if measured else None,
                effective_configuration=job.effective_configuration,
                artifacts=(scripted.effective_version_id,) if measured else (),
                measurement_refs=("execution-fixture-measurement",) if measured else (),
                outcome=scripted.outcome,
                validated=True if measured else None,
                usage=JobUsage(
                    improver_calls=1,
                    target_measurements=1,
                    training_steps=scripted.training_steps,
                )
                if measured
                else JobUsage(),
                run_id=job.run_id,
                submitted_at=job.submitted_at,
            )
        status = "failed" if scripted.outcome == "failed" else scripted.outcome
        return ImprovementJob(
            job_id=job.job_id,
            plan_digest=job.plan_digest,
            status=status,
            request_digest=job.request_digest,
            effective_configuration=job.effective_configuration,
            failure_kind=scripted.failure_kind,
            error=scripted.error,
            run_id=job.run_id,
            submitted_at=job.submitted_at,
        )


@dataclass(frozen=True)
class ScriptedCall:
    tool: str
    arguments: Mapping[str, object]


@dataclass
class ScriptedTurn:
    calls: tuple[ScriptedCall, ...]
    decision: Mapping[str, object]

    def final_text(self) -> str:
        return json.dumps(self.decision)


@dataclass
class ScriptedRuntime:
    """A deterministic stand-in for the GPT-5.6 + Pi session.

    It plays the model's role: it issues the scripted tool calls through the
    same transport a live session uses, then returns its decision line. The
    contract enforcement exercised is identical to live mode; only the model
    is fake, so results from it are fixture results.
    """

    turns: tuple[ScriptedTurn, ...]
    transcript: list[Mapping[str, object]] = field(default_factory=list)
    _turn_index: int = 0
    supports_campaign_deadline = True

    def run_turn(self, instructions: str, tools: ToolClient, context) -> TurnResult:
        import time

        if context.get("deadline", float("inf")) <= time.monotonic():
            raise TimeoutError("Fixture campaign deadline expired")
        if self._turn_index >= len(self.turns):
            return TurnResult(
                final_text='{"action": "stop", "rationale": "fixture turns exhausted"}'
            )
        turn = self.turns[self._turn_index]
        self._turn_index += 1
        for call in turn.calls:
            if context.get("deadline", float("inf")) <= time.monotonic():
                raise TimeoutError("Fixture campaign deadline expired")
            result = tools.call(call.tool, dict(call.arguments))
            self.transcript.append(
                {"tool": call.tool, "arguments": dict(call.arguments), "result": result}
            )
        return TurnResult(final_text=turn.final_text())


def fixture_sft_catalog(*, available: bool = True) -> FixtureCatalog:
    return FixtureCatalog(
        MethodCapability(
            method="sft",
            target_kind="model",
            supported_artifacts=frozenset({"model"}),
            available=available,
            unavailable_reason=None if available else "no training runtime",
            prerequisites=(MethodPrerequisite("training runtime", available),),
            configuration_schema={
                "type": "object",
                "required": ["algorithm", "checkpoint", "sampling", "total_steps"],
            },
        )
    )

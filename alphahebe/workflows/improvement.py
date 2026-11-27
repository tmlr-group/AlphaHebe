"""Multi-turn improver campaign: sessions, decisions, and recovery.

One campaign drives successive improver sessions against the tool backend.
Each turn hands the runtime the improver instructions plus the current
observation and budget state; the runtime (Pi with GPT-5.6 in live mode, a
scripted fixture in tests) calls the contract tools. Terminal decisions
(``investigate``/``retain``/``stop``) and every accepted job are journaled as
durable records bound to the run identity, and the backend replays the
journal on construction, so a restarted campaign reconciles instead of
resubmitting work. The incumbent version is only ever replaced by a measured
``improved`` job; it is never overwritten directly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from alphahebe.optimization.lifecycle.admission import (
    ImproverToolBackend,
    ToolError,
    campaign_journal_path,
    parse_journal,
)
from alphahebe.optimization.lifecycle.contracts.improvement import PLAN_ACTIONS, Observation
from alphahebe.optimization.lifecycle.contracts.runtime import (
    ImproverRuntime,
    ToolClient,
    TurnResult,
)

DECISION_INSTRUCTIONS = """You are the AlphaHebe improver agent.

Each turn you receive the current observation of the target run and the
remaining campaign budget. Diagnose from the evidence you can see, then act
exclusively through the registered tools: `observe` (evidence), `capabilities`
(what may run and why), `diagnose` (one bounded diagnostic operation with its
own budget), `submit` (an improvement plan), `status` (a submitted job) and
`cancel`. Evidence you cannot see does not exist; do not fabricate
trajectories or scores, and do not treat correlation as causation.

Rules:
- If the observation is invalid or the evidence is insufficient, decide
  `investigate` (optionally running a bounded `diagnose` first), `retain` or
  `stop`; never force training.
- Submit only methods the capability catalog reports available, with fully
  resolved configuration and a budget the campaign can still cover.
- After submitting, poll `status` to learn the job outcome before deciding
  the next step.
- Preserve tool errors as errors; a failed measurement is not a zero score.
- Finish every turn with exactly one JSON decision line:
  {"action": "improve_model" | "improve_harness" | "investigate" | "retain" | "stop",
   "rationale": "<one paragraph, citing evidence references>",
   "evidence_refs": ["..."], ...plan fields for improvement actions...}
"""


@dataclass
class CampaignState:
    incumbent_version: str | None = None
    turns: int = 0
    decisions: tuple[Mapping[str, object], ...] = ()
    terminal: str | None = None
    errors: tuple[str, ...] = ()


@dataclass
class ImproverCampaign:
    backend: ImproverToolBackend
    runtime: ImproverRuntime
    max_turns: int = 4
    state: CampaignState = field(default_factory=CampaignState)

    def run(self, observation: Observation | None = None) -> CampaignState:
        recovered = self.backend.bind_campaign(self.max_turns)
        self.state.turns = recovered["turns"]
        self.state.decisions = tuple(
            entry.payload for entry in self.backend.entries() if entry.kind == "decision"
        )
        self.state.errors = tuple(
            entry.payload["error"]
            for entry in self.backend.entries()
            if entry.kind == "turn_completed" and entry.payload.get("error") is not None
        )
        self.state.terminal = next(
            (
                item["action"]
                for item in reversed(self.state.decisions)
                if item.get("action") in {"retain", "stop"}
            ),
            None,
        )
        if self.state.terminal is not None:
            self.state.incumbent_version = self.backend.incumbent_version
            return self.state
        if not getattr(self.runtime, "supports_campaign_deadline", False):
            raise ValueError("Campaign runtime must support its invocation deadline")
        validate = getattr(self.runtime, "validate_campaign_deadline", None)
        if validate is not None:
            validate()
        observation = observation or self._observe()
        while self.state.terminal is None and self.state.turns < self.max_turns:
            if self.backend.remaining_seconds() <= 0:
                self._record_decision(
                    {
                        "action": "stop",
                        "rationale": "campaign wall budget exhausted",
                        "evidence_refs": [],
                    }
                )
                self.state.terminal = "stop"
                break
            remaining = self.backend.budget_snapshot()
            if (remaining.get("improver_calls") or 0) < 1:
                self._record_decision(
                    {
                        "action": "retain",
                        "rationale": "campaign improver-call budget is exhausted; "
                        "keep the incumbent",
                        "evidence_refs": [],
                    }
                )
                self.state.terminal = "retain"
                break
            self.state.incumbent_version = self.backend.incumbent_version
            instructions = self._instructions(observation, remaining)
            turn, deadline = self.backend.reserve_turn()
            self.state.turns = turn
            try:
                result = self.runtime.run_turn(instructions, self._client(), {"deadline": deadline})
            except Exception as exc:
                # Runtime failures (e.g. a Pi session error) enter the
                # campaign error path, never a silent or scored outcome.
                self.state.errors = (*self.state.errors, f"{type(exc).__name__}: {exc}"[:200])
                self.backend.journal(
                    "turn_completed",
                    {"turn": turn, "status": "failed", "error": self.state.errors[-1]},
                )
                continue
            decision = self._decision_from(result)
            if decision is None:
                self.state.errors = (*self.state.errors, result.final_text[:200])
                self.backend.journal(
                    "turn_completed",
                    {"turn": turn, "status": "failed", "error": self.state.errors[-1]},
                )
                continue
            try:
                self._record_decision(decision)
            except (ValueError, TypeError):
                # Malformed decision payloads (non-finite floats, non-iterable
                # evidence refs) are model-input errors, not campaign crashes:
                # record and continue.
                self.state.errors = (*self.state.errors, result.final_text[:200])
                self.backend.journal(
                    "turn_completed",
                    {"turn": turn, "status": "failed", "error": self.state.errors[-1]},
                )
                continue
            self.backend.journal("turn_completed", {"turn": turn, "status": "complete"})
            action = decision.get("action")
            if action not in PLAN_ACTIONS:
                self.state.errors = (*self.state.errors, f"unknown action {action!r}")
                continue
            if action in {"retain", "stop"}:
                self.state.terminal = action
            observation = self._observe()
        if self.state.terminal is None:
            self._record_decision(
                {
                    "action": "stop",
                    "rationale": "turn limit reached without a terminal decision",
                    "evidence_refs": [],
                }
            )
            self.state.terminal = "stop"
        self.state.incumbent_version = self.backend.incumbent_version
        return self.state

    # -- internals ---------------------------------------------------------

    def _observe(self) -> Observation:
        record = self.backend.call("observe", {})
        return _observation_from_record(record)

    def _instructions(self, observation: Observation, remaining: Mapping) -> str:
        return (
            f"{DECISION_INSTRUCTIONS}\n\n"
            f"Current observation (JSON):\n{json.dumps(_shrink(observation), default=str)}\n\n"
            f"Remaining campaign budget: {json.dumps(remaining)}\n"
            f"Incumbent version: {self.state.incumbent_version or 'none yet'}\n"
        )

    def _client(self) -> ToolClient:
        backend = self.backend

        class _Client:
            def call(self, name: str, arguments: Mapping[str, object]) -> object:
                try:
                    return backend.call(name, arguments)
                except ToolError as exc:
                    return {"error": {"kind": exc.kind, "message": str(exc)}}

        return _Client()

    def _decision_from(self, result: TurnResult) -> Mapping[str, object] | None:
        for line in reversed(result.final_text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    decision = json.loads(line)
                except ValueError:
                    continue
                # Guard the membership test on type: a degenerate action
                # (list/dict from the model) is unhashable and must fall
                # through to the final-text error path, not crash the parse.
                action = decision.get("action") if isinstance(decision, dict) else None
                if isinstance(action, str) and action in PLAN_ACTIONS:
                    return decision
        return None

    def _record_decision(self, decision: Mapping[str, object]) -> None:
        entry = {
            "action": decision.get("action"),
            "rationale": decision.get("rationale", ""),
            "evidence_refs": list(decision.get("evidence_refs") or ()),
        }
        self.state.decisions = (*self.state.decisions, entry)
        self.backend.journal("decision", entry)


def _observation_from_record(record: Mapping[str, object]) -> Observation:
    from alphahebe.optimization.lifecycle.contracts.improvement import (
        ExecutionReference,
        TrajectoryReference,
    )

    return Observation(
        run_id=record["run_id"],
        target_version_id=record["target_version_id"],
        target_kind=record["target_kind"],
        valid=record["valid"],
        permitted_measurements=tuple(record["permitted_measurements"]),
        measured=dict(record.get("measured") or {}),
        executions=tuple(
            ExecutionReference(
                execution_id=item["execution_id"],
                kind=item["kind"],
                status=item["status"],
                error=item.get("error"),
            )
            for item in record.get("executions") or ()
        ),
        trajectories=tuple(
            TrajectoryReference(
                location=item["location"],
                media_type=item["media_type"],
                available=item["available"],
                detail=item.get("detail"),
            )
            for item in record.get("trajectories") or ()
        ),
        errors=tuple(record.get("errors") or ()),
    )


def replay_campaign(journal_dir: Path, run_id: str) -> dict:
    """Rebuild campaign state from the journal after a restart.

    This is recovery, not replay execution: submitted jobs are recovered by
    their durable identities, and the tool backend's journal replay
    deduplicates resubmissions on ``request_digest``.
    """

    state = {"run_id": run_id, "decisions": [], "jobs": [], "incumbent_version": None}
    submission_order: dict[str, int] = {}
    incumbent_position = -1
    for entry in parse_journal(campaign_journal_path(journal_dir, run_id)):
        kind, payload = entry.kind, entry.payload
        if kind == "decision":
            state["decisions"].append(payload)
            if payload.get("action") in {"retain", "stop"}:
                state["terminal"] = payload["action"]
        elif kind == "submission_accepted":
            state["jobs"].append(payload)
            submission_order[payload["job_id"]] = len(submission_order)
        elif kind == "status_served" and payload.get("status") == "succeeded":
            job_id = payload["job_id"]
            if (
                payload.get("outcome") == "improved"
                and payload.get("effective_version_id")
                and submission_order.get(job_id, -1) > incumbent_position
            ):
                incumbent_position = submission_order[job_id]
                state["incumbent_version"] = payload["effective_version_id"]
    return state


def _shrink(observation: Observation) -> dict:
    return {
        "run_id": observation.run_id,
        "target_version_id": observation.target_version_id,
        "target_kind": observation.target_kind,
        "valid": observation.valid,
        "permitted_measurements": list(observation.permitted_measurements),
        "measured": dict(observation.measured),
        "executions": [
            {
                "execution_id": item.execution_id,
                "kind": item.kind,
                "status": item.status,
                "error": item.error,
            }
            for item in observation.executions
        ],
        "trajectories": [
            {"location": item.location, "available": item.available}
            for item in observation.trajectories
        ],
        "errors": list(observation.errors),
    }

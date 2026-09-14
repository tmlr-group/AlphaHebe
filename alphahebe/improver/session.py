"""Multi-turn improver campaign: sessions, decisions, and recovery.

One campaign drives successive improver sessions against the tool backend.
Each turn hands the runtime the improver instructions plus the current
observation and budget state; the runtime (Pi with GPT-5.6 in live mode, a
scripted fixture in tests) calls the contract tools. Terminal decisions
(``investigate``/``retain``/``stop``) and every accepted job are journaled as
durable records bound to the run identity, and a restarted campaign replays
the journal instead of resubmitting work. The incumbent version is only ever
replaced by a measured ``improved`` job; it is never overwritten directly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from alphahebe.improver.contracts import (
    PLAN_ACTIONS,
    ImprovementPlan,
    Observation,
)
from alphahebe.improver.tools import ImproverToolBackend, ToolError

DECISION_INSTRUCTIONS = """You are the AlphaHebe improver agent.

Each turn you receive the current observation of the target run and the
remaining campaign budget. Diagnose from the evidence you can see, then act
exclusively through the registered tools: `observe` (evidence), `capabilities`
(what may run and why), `submit` (an improvement plan), `status` (a submitted
job) and `cancel`. Evidence you cannot see does not exist; do not fabricate
trajectories or scores, and do not treat correlation as causation.

Rules:
- If the observation is invalid or the evidence is insufficient, decide
  `investigate`, `retain` or `stop`; never force training.
- Submit only methods the capability catalog reports available, with fully
  resolved configuration and a budget the campaign can still cover.
- Preserve tool errors as errors; a failed measurement is not a zero score.
- Finish every turn with exactly one JSON decision line:
  {"action": "improve_model" | "improve_harness" | "investigate" | "retain" | "stop",
   "rationale": "<one paragraph, citing evidence references>",
   "evidence_refs": ["..."], ...plan fields for improvement actions...}
"""


class ImproverRuntime(Protocol):
    """One improver session: consumes instructions, drives tools, returns a decision."""

    def run_turn(
        self, instructions: str, tools: ToolClient, context: Mapping[str, object]
    ) -> TurnResult: ...


class ToolClient(Protocol):
    """The transport the runtime uses to reach the tool backend."""

    def call(self, name: str, arguments: Mapping[str, object]) -> object: ...


@dataclass(frozen=True)
class TurnResult:
    final_text: str
    tool_calls: tuple[Mapping[str, object], ...] = ()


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
        observation = observation or self._observe()
        while self.state.terminal is None and self.state.turns < self.max_turns:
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
            instructions = self._instructions(observation, remaining)
            result = self.runtime.run_turn(instructions, self._client(), {})
            self.state.turns += 1
            decision = self._decision_from(result)
            if decision is None:
                self.state.errors = (*self.state.errors, result.final_text[:200])
                continue
            self._record_decision(decision)
            action = decision.get("action")
            if action not in PLAN_ACTIONS:
                self.state.errors = (*self.state.errors, f"unknown action {action!r}")
                continue
            if action in {"retain", "stop"}:
                self.state.terminal = action
            elif action == "investigate":
                observation = self._observe()
            else:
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
        return self.state

    # -- internals ---------------------------------------------------------

    def _observe(self) -> Observation:
        from alphahebe.improver.contracts import Observation as _Observation

        record = self.backend.call("observe", {})
        return _Observation(
            run_id=record["run_id"],
            target_version_id=record["target_version_id"],
            target_kind=record["target_kind"],
            valid=record["valid"],
            permitted_measurements=tuple(record["permitted_measurements"]),
            measured=dict(record.get("measured") or {}),
            executions=tuple(),
            trajectories=tuple(),
            errors=tuple(record.get("errors") or ()),
        )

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
                if isinstance(decision, dict) and decision.get("action") in PLAN_ACTIONS:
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


def _shrink(observation: Observation) -> dict:
    return {
        "run_id": observation.run_id,
        "target_version_id": observation.target_version_id,
        "target_kind": observation.target_kind,
        "valid": observation.valid,
        "permitted_measurements": list(observation.permitted_measurements),
        "measured": dict(observation.measured),
        "errors": list(observation.errors),
    }


def replay_campaign(journal_dir: Path, run_id: str) -> dict:
    """Rebuild campaign state from the journal after a restart.

    This is recovery, not replay execution: submitted jobs are recovered by
    their durable identities so the next session reconciles instead of
    duplicating (the backend deduplicates on ``request_digest`` anyway).
    """

    path = journal_dir / f"campaign-{run_id}.jsonl"
    state = {"run_id": run_id, "decisions": [], "jobs": [], "incumbent_version": None}
    if not path.exists():
        return state
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        kind, payload = entry["kind"], entry["payload"]
        if kind == "decision":
            state["decisions"].append(payload)
            if payload.get("action") in {"retain", "stop"}:
                state["terminal"] = payload["action"]
        elif kind == "submission_accepted":
            state["jobs"].append(payload)
        elif kind == "status_served" and payload.get("status") == "succeeded":
            state.setdefault("measured_jobs", []).append(payload)
            if payload.get("outcome") == "improved" and payload.get("effective_version_id"):
                state["incumbent_version"] = payload["effective_version_id"]
    return state


def decision_plan(decision: Mapping[str, object]) -> ImprovementPlan | None:
    """Build the contract record for an evidence-only terminal decision."""

    action = decision.get("action")
    if action not in {"investigate", "retain", "stop"}:
        return None
    return ImprovementPlan(
        parent_version_id=str(decision.get("parent_version_id") or "unknown"),
        action=action,
        rationale=str(decision.get("rationale") or ""),
        evidence_refs=tuple(decision.get("evidence_refs") or ()),
    )

"""Agent-facing improver tools enforcing the shared contracts at execution.

The tool server is the one place where the improver's actions meet the shared
contracts: every observation, capability lookup, submission, status poll,
diagnostic and cancellation goes through here, so budgets are reserved before
execution and settled against measured usage, submissions are deduplicated on
``(run_id, request_digest)``, the incumbent is only ever replaced by a
measured ``improved`` job and every decision is journaled. The journal is the
recovery log: constructing a backend over an existing journal replays it, so
a restarted campaign reconciles instead of resubmitting. One campaign journal
has one live writer; recovery assumes the previous writer is gone before a
new backend opens the same journal. Bindings (Pi
extensions, fixtures) only translate transports; they must not reimplement
these rules.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import secrets
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from alphahebe.control.improvement.contracts import (
    IMPROVE_ACTIONS,
    DiagnosticRequest,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
    JobUsage,
    MethodCapability,
    Observation,
)

TOOL_NAMES = frozenset({"observe", "capabilities", "submit", "status", "cancel", "diagnose"})


class ToolError(RuntimeError):
    """A structured tool failure; the agent preserves it, never zeroes it."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class ObservationSource(Protocol):
    def observation(self) -> Observation: ...


class MethodCatalog(Protocol):
    def capabilities(self) -> tuple[MethodCapability, ...]: ...


class DiagnosticsSource(Protocol):
    """Bounded diagnostic operations the observation adapter supports."""

    def diagnose(self, operation: str, parameters: Mapping[str, object]) -> Observation: ...


class ImprovementJobStore(Protocol):
    """B-side execution integration point (fixtures today, Diana/Apollo later).

    Bind every returned job to the supplied identity. After an ambiguous
    dispatch, status must reconcile that job ID without dispatching it again.
    A definitive non-start can be represented by a linked failed/cancelled
    record with measured zero execution usage; an unknown ID is not proof of
    a non-start and leaves the campaign reservation in place.
    """

    def submit(self, plan: ImprovementPlan, job_id: str, run_id: str) -> ImprovementJob: ...

    def status(self, job_id: str) -> ImprovementJob: ...

    def cancel(self, job_id: str) -> ImprovementJob: ...


def campaign_journal_path(journal_dir: Path, run_id: str) -> Path:
    """The one owner of the campaign journal filename convention."""

    return journal_dir / f"campaign-{run_id}.jsonl"


def parse_journal(path: Path) -> tuple[JournalEntry, ...]:
    """Read a journal, tolerating a torn final line from a crashed writer."""

    if not path.exists():
        return ()
    entries = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            entries.append(
                JournalEntry(data["run_id"], data["kind"], data["payload"], data["sequence"])
            )
        except (ValueError, KeyError, TypeError):
            if index == len(lines) - 1:
                break  # torn trailing write; everything before it is durable
            raise
    return tuple(entries)


@dataclass(frozen=True)
class JournalEntry:
    """One durable campaign event; the journal is the session recovery log."""

    run_id: str
    kind: str
    payload: Mapping[str, object]
    sequence: int = 0

    def to_json(self) -> str:
        return json.dumps(
            {
                "run_id": self.run_id,
                "kind": self.kind,
                "payload": dict(self.payload),
                "sequence": self.sequence,
            },
            sort_keys=True,
            allow_nan=False,
        )


class CampaignLedger:
    """Campaign budget accounting: reserve at submission, settle on measurement.

    Usage is counted exactly once per job: a submission reserves the plan's
    declared budget, and the first terminal status observation settles the
    reservation against the job's measured usage. Repeated polls of a settled
    job are free.
    """

    def __init__(self, budget: ImprovementBudget) -> None:
        self._lock = threading.Lock()
        self._initial = budget
        self._usage = {
            name: 0
            for name in (
                "improver_calls",
                "diagnostics",
                "target_measurements",
                "optimizer_calls",
            )
        }
        self._training_steps = 0

    def check_and_reserve(self, plan: ImprovementPlan) -> None:
        """Atomically refuse an uncoverable plan or charge its declared budget.

        Check and reserve share one ledger lock, so concurrent submissions
        cannot both pass the gate against the same remainder.
        """

        assert plan.budget is not None
        with self._lock:
            if (
                self._initial.training_steps is not None
                and plan.budget.training_steps is None
                and plan.action == "improve_model"
            ):
                raise ToolError(
                    "budget_exhausted", "a capped campaign cannot admit uncapped training"
                )
            labels = {
                "improver_calls": "improver-call",
                "diagnostics": "diagnostics",
                "target_measurements": "measurement",
                "optimizer_calls": "optimizer-call",
            }
            for name, used in self._usage.items():
                if getattr(plan.budget, name) > getattr(self._initial, name) - used:
                    if name == "improver_calls" and used >= self._initial.improver_calls:
                        raise ToolError(
                            "budget_exhausted", "campaign improver-call budget is exhausted"
                        )
                    raise ToolError(
                        "budget_exhausted", f"plan {labels[name]} budget exceeds what remains"
                    )
            if plan.budget.training_steps is not None and (
                self._initial.training_steps is not None
                and plan.budget.training_steps > self._initial.training_steps - self._training_steps
            ):
                raise ToolError("budget_exhausted", "plan training budget exceeds what remains")
            for name in self._usage:
                self._usage[name] += getattr(plan.budget, name)
            if plan.budget.training_steps is not None:
                self._training_steps += plan.budget.training_steps

    def release(self, plan: ImprovementPlan) -> None:
        """Reverse a reservation when the store rejected the dispatch."""

        self.release_budget(plan.budget)

    def release_budget(self, reserved: ImprovementBudget | None) -> None:
        """Reverse one reservation (fixed amounts, no measured usage).

        A null reservation releases nothing: releasing without a reservation
        would mint budget.
        """

        if reserved is None:
            return
        with self._lock:
            for name in self._usage:
                self._usage[name] -= getattr(reserved, name)
            if reserved.training_steps is not None:
                self._training_steps -= reserved.training_steps

    def rebuild_reservation(self, reserved: ImprovementBudget) -> None:
        """Re-create a journaled reservation during recovery (no gate)."""

        with self._lock:
            for name in self._usage:
                self._usage[name] += getattr(reserved, name)
            if reserved.training_steps is not None:
                self._training_steps += reserved.training_steps

    def settle_usage(self, reserved: ImprovementBudget | None, usage: JobUsage | None) -> None:
        """Release one reservation and account its measured usage.

        Categories settle individually. Unknown usage keeps its reservation;
        only a measured value, including measured zero, releases the cap.
        """

        if usage is None:
            return
        with self._lock:
            for name in self._usage:
                measured = getattr(usage, name)
                if measured is not None:
                    self._usage[name] -= getattr(reserved, name) if reserved is not None else 0
                    self._usage[name] += measured
            if usage.training_steps is not None:
                if reserved is not None and reserved.training_steps is not None:
                    self._training_steps -= reserved.training_steps
                self._training_steps += usage.training_steps

    def check_and_charge_diagnostic(self) -> None:
        """Atomically gate one diagnostic on remaining budget and charge it."""

        with self._lock:
            if self._usage["diagnostics"] >= self._initial.diagnostics:
                raise ToolError("budget_exhausted", "campaign diagnostics budget is exhausted")
            self._usage["diagnostics"] += 1

    def charge_diagnostic(self) -> None:
        with self._lock:
            self._usage["diagnostics"] += 1

    def snapshot(self) -> dict[str, int | None]:
        with self._lock:
            snapshot = {
                name: None
                if getattr(self._initial, name) is None
                else max(0, getattr(self._initial, name) - used)
                for name, used in self._usage.items()
            }
            snapshot["training_steps"] = (
                None
                if self._initial.training_steps is None
                else max(0, self._initial.training_steps - self._training_steps)
            )
            return snapshot


class ImproverToolBackend:
    """Contract enforcement shared by every runtime binding (Pi or fixture)."""

    def __init__(
        self,
        run_id: str,
        observation_source: ObservationSource,
        catalog: MethodCatalog,
        jobs: ImprovementJobStore,
        journal_dir: Path,
        budget: ImprovementBudget,
        diagnostics: DiagnosticsSource | None = None,
    ) -> None:
        self.run_id = run_id
        self._observation_source = observation_source
        self._catalog = catalog
        self._jobs = jobs
        self._diagnostics = diagnostics
        self._ledger = CampaignLedger(budget)
        self._budget = budget
        self._lock = threading.Lock()
        self._jobs_index: dict[str, str] = {}
        self._request_index: dict[tuple[str, str], str] = {}
        self._settled: set[str] = set()
        self._reserved: dict[str, ImprovementBudget] = {}
        self._dispatch_pending: set[str] = set()
        self._incumbent_position: int = -1
        self._journal_path = campaign_journal_path(journal_dir, run_id)
        journal_dir.mkdir(parents=True, exist_ok=True)
        self._sequence = 0
        self._journal_lock = threading.Lock()
        self.incumbent_version: str | None = None
        self._truncate_torn_tail()
        self._recover()
        entries = self.entries()
        definitions = [entry.payload for entry in entries if entry.kind == "campaign_budget"]
        if definitions:
            if len(definitions) != 1 or definitions[0] != asdict(budget):
                raise ValueError("Campaign budget changed across restart")
        elif entries:
            raise ValueError(
                "Legacy campaign journal has no immutable budget; reconcile it read-only"
            )
        else:
            self.journal("campaign_budget", asdict(budget))
        self._campaign = None
        self._monotonic_deadline = None
        self._clock_lock = threading.Lock()
        self._last_seen = 0.0
        for entry in self.entries():
            if entry.kind == "campaign_limits":
                if self._campaign is not None:
                    raise ValueError("Campaign has duplicate limit bindings")
                self._campaign = dict(entry.payload)
                self._last_seen = max(self._last_seen, self._campaign["started_at"])
            elif entry.kind == "campaign_clock":
                self._last_seen = max(self._last_seen, entry.payload["observed_at"])
        if self._campaign is not None:
            if time.time() < self._last_seen:
                raise ValueError("Campaign wall clock moved backwards; cannot restore deadline")
            self._bind_monotonic_deadline()

    def _bind_monotonic_deadline(self):
        deadline = self._campaign.get("deadline")
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            raise ValueError("Invalid persisted campaign deadline")
        self._monotonic_deadline = time.monotonic() + max(0.0, deadline - time.time())

    def bind_campaign(self, max_turns: int, *, deadline: float | None = None) -> dict:
        """Bind one durable campaign clock and turn allowance to this backend."""
        if type(max_turns) is not int or max_turns < 1:
            raise ValueError("max_turns must be a positive integer")
        if deadline is not None and (
            type(deadline) not in (int, float) or not math.isfinite(deadline)
        ):
            raise ValueError("Campaign deadline must be finite")
        with self._lock:
            if self._campaign is None:
                started_at = time.time()
                expiry = started_at + self._budget.wall_seconds
                limits = {
                    "max_turns": max_turns,
                    "deadline": min(expiry, deadline) if deadline is not None else expiry,
                    "started_at": started_at,
                }
                self.journal("campaign_limits", limits)
                self._campaign = limits
                self._last_seen = started_at
                self._bind_monotonic_deadline()
            if self._campaign.get("max_turns") != max_turns:
                raise ValueError("Campaign max_turns changed across restart")
            deadline = self._campaign.get("deadline")
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise ValueError("Invalid persisted campaign deadline")
            turns = [entry for entry in self.entries() if entry.kind == "turn_started"]
            completed = {
                entry.payload["turn"] for entry in self.entries() if entry.kind == "turn_completed"
            }
            if any(entry.payload["turn"] not in completed for entry in turns):
                raise RuntimeError(
                    "Campaign turn outcome is unknown; reconcile before continuation"
                )
            return {"turns": len(turns), "deadline": deadline}

    def remaining_seconds(self) -> float | None:
        if self._campaign is None:
            return None
        return max(
            0.0,
            min(
                self._campaign["deadline"] - time.time(),
                self._monotonic_deadline - time.monotonic(),
            ),
        )

    def reserve_turn(self) -> tuple[int, float]:
        with self._lock:
            remaining = self.remaining_seconds()
            if remaining is None:
                raise RuntimeError("Campaign limits must be bound before dispatch")
            used = sum(entry.kind == "turn_started" for entry in self.entries())
            if remaining <= 0 or used >= self._campaign["max_turns"]:
                raise ToolError("budget_exhausted", "Campaign turn or wall budget is exhausted")
            self._record_clock()
            turn = used + 1
            self.journal("turn_started", {"turn": turn})
            return turn, time.monotonic() + remaining

    def _check_dispatch_deadline(self, seconds: float | None = None) -> None:
        remaining = self.remaining_seconds()
        if remaining is not None and (
            remaining <= 0 or (seconds is not None and seconds > remaining)
        ):
            raise ToolError(
                "budget_exhausted", "Operation exceeds the remaining campaign wall budget"
            )
        if remaining is not None:
            self._record_clock()

    def _record_clock(self):
        with self._clock_lock:
            now = time.time()
            if now < self._last_seen:
                raise ToolError("budget_exhausted", "Campaign wall clock moved backwards")
            self.journal("campaign_clock", {"observed_at": now})
            self._last_seen = now

    # -- journal -----------------------------------------------------------

    def journal(self, kind: str, payload: Mapping[str, object]) -> JournalEntry:
        with self._journal_lock:
            self._sequence += 1
            entry = JournalEntry(self.run_id, kind, payload, self._sequence)
            with self._journal_path.open("a", encoding="utf-8") as handle:
                handle.write(entry.to_json() + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            descriptor = os.open(self._journal_path.parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            return entry

    def entries(self) -> tuple[JournalEntry, ...]:
        return parse_journal(self._journal_path)

    def _truncate_torn_tail(self) -> None:
        """Drop a crash-torn trailing line so appends start on a clean boundary.

        Only an UNPARSEABLE unterminated tail counts as torn: a complete
        final record that merely lost its newline is preserved.
        """

        if not self._journal_path.exists():
            return
        text = self._journal_path.read_text(encoding="utf-8")
        lines = text.splitlines()
        dropped = False
        if text and not text.endswith("\n") and lines:
            import json as _json

            try:
                _json.loads(lines[-1])
            except ValueError:
                lines = lines[:-1]
                dropped = True
        kept = [line for line in lines if line.strip()]
        unterminated = bool(text) and not text.endswith("\n")
        if dropped or len(kept) != len(lines) or unterminated:
            # Always leave the file newline-terminated so the next append
            # cannot glue onto an unterminated (possibly torn) record.
            self._journal_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")

    def _recover(self) -> None:
        """Replay the journal so a restarted campaign reconciles, not resubmits.

        Accepted jobs re-reserve their journaled plan budget (in-flight jobs
        keep their reservation), terminal ``status_served`` entries settle it
        against measured usage, and incumbent promotion follows submission
        order so an older job can never regress it.
        """

        settled_with_usage: set[str] = set()
        diagnostics_started = 0
        diagnostics_completed = 0
        for entry in self.entries():
            self._sequence = max(self._sequence, entry.sequence)
            payload = entry.payload
            if entry.kind in {"submission_intent", "submission_accepted"}:
                job_id = payload["job_id"]
                self._request_index[(self.run_id, payload["request_digest"])] = job_id
                self._jobs_index[job_id] = payload["request_digest"]
                fields = dict(payload.get("budget") or {})
                if not fields:
                    # Conservative legacy fallback for pre-budget journals.
                    fields = {"improver_calls": 1, "wall_seconds": 1.0, "target_measurements": 1}
                budget = ImprovementBudget(**fields)
                if job_id not in self._reserved:
                    self._reserved[job_id] = budget
                    self._ledger.rebuild_reservation(budget)
                if entry.kind == "submission_intent":
                    self._dispatch_pending.add(job_id)
                else:
                    self._dispatch_pending.discard(job_id)
            elif entry.kind == "submission_reconciled":
                self._dispatch_pending.discard(payload["job_id"])
            elif entry.kind == "diagnostic_started":
                diagnostics_started += 1
            elif entry.kind == "diagnostic_completed":
                diagnostics_completed += 1
                self._ledger.charge_diagnostic()
            elif entry.kind == "diagnostic_refunded":
                # The live execution failed and refunded; recovery must not
                # re-charge it as a crash-mid-diagnostic.
                diagnostics_started -= 1
            elif entry.kind == "status_served":
                job_id = payload["job_id"]
                terminal = payload.get("status") in {
                    "succeeded",
                    "failed",
                    "cancelled",
                }
                # Ownership mirrors the live path: only this campaign's own
                # submissions settle; a foreign job's poll is inert here, so
                # it can neither mint budget nor consume a settle slot.
                if terminal and job_id in self._jobs_index and job_id not in settled_with_usage:
                    settled_with_usage.add(job_id)
                    self._settled.add(job_id)
                    if payload.get("usage"):
                        self._ledger.settle_usage(
                            self._reserved.get(job_id), JobUsage(**dict(payload["usage"]))
                        )
                    else:
                        self._ledger.settle_usage(self._reserved.get(job_id), None)
                if (
                    payload.get("status") == "succeeded"
                    and payload.get("outcome") == "improved"
                    and payload.get("effective_version_id")
                    and job_id in self._jobs_index
                ):
                    position = list(self._jobs_index).index(job_id)
                    if position > self._incumbent_position:
                        self._incumbent_position = position
                        self.incumbent_version = payload["effective_version_id"]
        for _ in range(diagnostics_started - diagnostics_completed):
            # A crash mid-diagnostic keeps its charge: the side-effecting
            # diagnostic may have run, and a restart must not refund it.
            self._ledger.charge_diagnostic()

    # -- tools -------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, object]) -> object:
        if name not in TOOL_NAMES:
            raise ToolError("unknown_tool", f"tool {name!r} is not registered")
        if not isinstance(arguments, Mapping):
            raise ToolError("invalid_arguments", "arguments must be an object")
        handler = {
            "observe": self._observe,
            "capabilities": self._capabilities,
            "submit": self._submit,
            "status": self._status,
            "cancel": self._cancel,
            "diagnose": self._diagnose,
        }[name]
        return handler(arguments)

    def _observe(self, arguments: Mapping[str, object]) -> dict:
        observation = self._observation_source.observation()
        self.journal(
            "observation_served",
            {"target_version_id": observation.target_version_id, "valid": observation.valid},
        )
        return _record_dict(observation)

    def _capabilities(self, arguments: Mapping[str, object]) -> dict:
        capabilities = self._catalog.capabilities()
        self.journal(
            "capabilities_served",
            {"methods": [{"method": c.method, "available": c.available} for c in capabilities]},
        )
        return {"capabilities": [_record_dict(c) for c in capabilities]}

    def _submit(self, arguments: Mapping[str, object]) -> dict:
        plan = _plan_from_arguments(arguments)
        # Reconcile the persisted request before consulting a newer observation.
        with self._lock:
            existing = self._request_index.get((self.run_id, plan.request_digest))
        if existing is not None:
            self.journal(
                "duplicate_submission",
                {"job_id": existing, "request_digest": plan.request_digest},
            )
            return self._status({"job_id": existing})
        observation = self._observation_source.observation()
        for capability in self._catalog.capabilities():
            if capability.method == plan.method:
                break
        else:
            raise ToolError("unknown_method", f"method {plan.method!r} is not in the catalog")
        try:
            plan.check_against(observation, capability)
        except (TypeError, ValueError) as exc:
            self.journal(
                "submission_rejected",
                {"reason": str(exc), "request_digest": plan.request_digest},
            )
            raise ToolError("invalid_submission", str(exc)) from exc
        # Check-and-reserve, then dispatch, all under the campaign lock:
        # concurrent submissions cannot both pass the gate, and the dedup
        # re-check closes the window where an identical concurrent submission
        # registered between the outer lookup and this critical section.
        import hashlib

        # The composite identity scopes the job id to one campaign: two
        # campaigns sharing a store must never adopt (or cancel) each other's
        # job by submitting the same request.
        composite = f"{self.run_id}:{plan.request_digest}".encode()
        job_id = f"job-{hashlib.sha256(composite).hexdigest()[:12]}"
        with self._lock:
            raced = self._request_index.get((self.run_id, plan.request_digest))
            if raced is not None:
                # This call reserved nothing; the winner's reservation stands.
                self.journal(
                    "duplicate_submission",
                    {"job_id": raced, "request_digest": plan.request_digest},
                )
                won = raced
            else:
                if self._campaign is not None and not getattr(
                    self._jobs, "supports_job_deadline", False
                ):
                    raise ToolError(
                        "unsupported_operation", "Job store does not enforce declared job deadlines"
                    )
                self._check_dispatch_deadline(plan.budget.wall_seconds)
                self._ledger.check_and_reserve(plan)
                assert plan.budget is not None
                payload = {
                    "job_id": job_id,
                    "request_digest": plan.request_digest,
                    "plan_digest": plan.digest,
                    "action": plan.action,
                    "method": plan.method,
                    "budget": _record_dict(plan.budget),
                }
                # A durable intent owns the identity and budget before dispatch.
                # Transport errors cannot prove that the worker did not start.
                self.journal("submission_intent", payload)
                self._request_index[(self.run_id, plan.request_digest)] = job_id
                self._jobs_index[job_id] = plan.request_digest
                self._reserved[job_id] = plan.budget
                self._dispatch_pending.add(job_id)
                try:
                    job = self._jobs.submit(plan, job_id, self.run_id)
                    self._validate_owned_job(job, job_id)
                except Exception as exc:
                    self.journal("dispatch_uncertain", {"job_id": job_id})
                    raise ToolError(
                        "dispatch_uncertain", f"{exc}; reconcile job {job_id!r} before retrying"
                    ) from exc
                won = None
                self.journal("submission_accepted", payload)
                self._dispatch_pending.discard(job_id)
        if won is not None:
            return self._status({"job_id": won})
        return _record_dict(job)

    def _status(self, arguments: Mapping[str, object]) -> dict:
        job_id = _require_job_id(arguments)
        try:
            job = self._jobs.status(job_id)
        except Exception as exc:
            if job_id in self._dispatch_pending:
                raise ToolError(
                    "dispatch_uncertain", f"job {job_id!r} needs dispatch reconciliation: {exc}"
                ) from exc
            raise
        with self._lock:
            owned_id = job_id if job_id in self._jobs_index else job.job_id
            if owned_id in self._jobs_index:
                self._validate_owned_job(job, owned_id)
            if owned_id in self._dispatch_pending:
                self.journal("submission_reconciled", {"job_id": owned_id})
                self._dispatch_pending.discard(owned_id)
        if job.status in {"succeeded", "failed", "cancelled"}:
            with self._lock:
                first_terminal = job.job_id not in self._settled
                if first_terminal and job.job_id in self._jobs_index:
                    # Only own submissions settle; a foreign job poll tracks
                    # nothing, so a later own submission of the same request
                    # can still settle and promote.
                    self._settled.add(job.job_id)
                    self._ledger.settle_usage(self._reserved.get(job.job_id), job.usage)
                # Promotion is idempotent via the submission position, not
                # coupled to the first terminal poll: a job first seen
                # 'uncertain' and later reconciled to improved must promote
                # the same way a restart or replay would.
                promotion = (
                    job.status == "succeeded"
                    and job.outcome == "improved"
                    and job.effective_version_id is not None
                    and job.job_id in self._jobs_index
                    and list(self._jobs_index).index(job.job_id) > self._incumbent_position
                )
                if promotion:
                    self._incumbent_position = list(self._jobs_index).index(job.job_id)
                    self.incumbent_version = job.effective_version_id
        self.journal(
            "status_served",
            {
                "job_id": job.job_id,
                "status": job.status,
                "outcome": job.outcome,
                "effective_version_id": job.effective_version_id,
                "usage": _record_dict(job.usage),
            },
        )
        return _record_dict(job)

    def _validate_owned_job(self, job: ImprovementJob, job_id: str) -> None:
        if (
            not isinstance(job, ImprovementJob)
            or job.job_id != job_id
            or job.run_id != self.run_id
            or job.request_digest != self._jobs_index[job_id]
        ):
            raise ToolError("dispatch_uncertain", "job store returned different request linkage")

    def _cancel(self, arguments: Mapping[str, object]) -> dict:
        job_id = _require_job_id(arguments)
        with self._lock:
            owned = job_id in self._jobs_index
        if not owned:
            # A job another campaign owns is not this campaign's to cancel.
            raise ToolError("unknown_job", f"job {job_id!r} is not one of this campaign's jobs")
        job = self._jobs.cancel(job_id)
        self.journal("cancel_requested", {"job_id": job.job_id, "status": job.status})
        return _record_dict(job)

    def _diagnose(self, arguments: Mapping[str, object]) -> dict:
        if self._diagnostics is None:
            raise ToolError(
                "unsupported_operation", "no diagnostic source is bound to this campaign"
            )
        observation = self._observation_source.observation()
        try:
            request = DiagnosticRequest(
                operation=str(arguments.get("operation") or ""),
                parent_version_id=observation.target_version_id,
                parameters=dict(arguments.get("parameters") or {}),
                budget=ImprovementBudget(**dict(arguments.get("budget") or {})),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ToolError("invalid_arguments", f"diagnostic payload is invalid: {exc}") from exc
        self._check_dispatch_deadline(request.budget.wall_seconds)
        settings = {}
        if self._campaign is not None:
            if "timeout_s" not in inspect.signature(self._diagnostics.diagnose).parameters:
                raise ToolError(
                    "unsupported_operation", "Diagnostic does not enforce its campaign deadline"
                )
            settings["timeout_s"] = min(request.budget.wall_seconds, self.remaining_seconds())
        self._ledger.check_and_charge_diagnostic()
        self.journal(
            "diagnostic_started",
            {
                "operation": request.operation,
                "request_digest": request.request_digest,
                "parent_version_id": request.parent_version_id,
            },
        )
        try:
            result = self._diagnostics.diagnose(request.operation, request.parameters, **settings)
        except Exception:
            # An exception cannot prove that no model or evaluator work happened.
            self.journal("diagnostic_failed", {"operation": request.operation})
            raise
        self.journal(
            "diagnostic_completed", {"operation": request.operation, "valid": result.valid}
        )
        return _record_dict(result)

    def budget_snapshot(self) -> dict[str, int | float | None]:
        result = self._ledger.snapshot()
        if self._campaign is not None:
            result["wall_seconds"] = self.remaining_seconds()
        return result


def _require_job_id(arguments: Mapping[str, object]) -> str:
    job_id = arguments.get("job_id")
    if not isinstance(job_id, str) or not job_id.strip():
        raise ToolError("invalid_arguments", "job_id must be a non-empty string")
    return job_id


def _record_dict(record: object) -> dict:
    def _wire_default(value: object) -> object:
        # asdict does not recurse into set/frozenset fields; emit the same
        # sorted array the canonical encoder emits, never a repr string.
        if isinstance(value, (set, frozenset)):
            return sorted(value)
        return str(value)

    return json.loads(json.dumps(asdict(record), allow_nan=False, default=_wire_default))


def _plan_from_arguments(arguments: Mapping[str, object]) -> ImprovementPlan:
    from alphahebe.control.improvement.contracts import DataReference, ValidationPlan

    if not isinstance(arguments, dict):
        raise ToolError("invalid_arguments", "arguments must be an object")
    # Guard the membership test on type first: an unhashable action must
    # reach this error, not a TypeError.
    action = arguments.get("action")
    if not isinstance(action, str) or action not in IMPROVE_ACTIONS:
        raise ToolError(
            "invalid_submission",
            "only improvement actions are submitted; "
            "investigate/retain/stop are returned as decisions, not jobs",
        )
    fields = dict(arguments)
    if isinstance(fields.get("evidence_refs"), (str, bytes)):
        raise ToolError("invalid_arguments", "evidence_refs must be a sequence, not a string")
    try:
        budget = dict(fields.get("budget") or {})
        fields["budget"] = ImprovementBudget(**budget)
        validation = dict(fields.get("validation") or {})
        fields["validation"] = (
            ValidationPlan(
                measurement=validation["measurement"],
                criteria=dict(validation.get("criteria") or {}),
            )
            if validation
            else None
        )
        fields["data_refs"] = tuple(
            DataReference(ref=item["ref"], kind=item["kind"], detail=item.get("detail"))
            for item in fields.get("data_refs") or []
        )
        fields["evidence_refs"] = tuple(fields.get("evidence_refs") or ())
        fields["configuration"] = dict(fields.get("configuration") or {})
        fields.setdefault("method", None)
        return ImprovementPlan(**fields)
    except (TypeError, ValueError, KeyError, OverflowError) as exc:
        raise ToolError("invalid_arguments", f"plan payload is not contract-shaped: {exc}") from exc


@dataclass
class ToolServer:
    """Loopback HTTP transport for the tools; contract rules live in the backend.

    The lifecycle skeleton (ephemeral ThreadingHTTPServer on a daemon thread)
    is shared in shape with the codex loopback; the route and auth semantics
    differ deliberately, so the two servers stay separate. The session token
    binds one Pi session to exactly one campaign; it is random per server by
    default so repository knowledge alone cannot drive a live campaign.
    """

    backend: ImproverToolBackend
    host: str = "127.0.0.1"
    port: int = 0
    session_token: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    _server: ThreadingHTTPServer | None = field(default=None, init=False, repr=False)

    def start(self) -> int:
        backend = self.backend
        token = self.session_token

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence per-request stderr noise
                return

            def do_GET(self):  # noqa: N802 - stdlib handler naming
                # Tools are POST-only; answer GET in the wire shape instead of
                # BaseHTTPRequestHandler's HTML 501.
                self._respond(
                    405,
                    {
                        "ok": False,
                        "error": {"kind": "method_not_allowed", "message": "tools are POST-only"},
                    },
                )

            def do_POST(self):  # noqa: N802 - stdlib handler naming
                if not self.path.startswith("/tool/"):
                    self._respond(
                        404,
                        {
                            "ok": False,
                            "error": {"kind": "unknown_route", "message": "unknown route"},
                        },
                    )
                    return
                name = self.path.rsplit("/", 1)[-1]
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(length) or b"{}")
                except (ValueError, TypeError) as exc:
                    self._respond(
                        400,
                        {
                            "ok": False,
                            "error": {
                                "kind": "invalid_payload",
                                "message": f"invalid payload: {exc}",
                            },
                        },
                    )
                    return
                if self.headers.get("X-Improver-Session") != token:
                    self._respond(
                        403,
                        {
                            "ok": False,
                            "error": {
                                "kind": "session_token_mismatch",
                                "message": "session token mismatch",
                            },
                        },
                    )
                    return
                try:
                    result = backend.call(name, body)
                    self._respond(200, {"ok": True, "result": result})
                except ToolError as exc:
                    self._respond(
                        200, {"ok": False, "error": {"kind": exc.kind, "message": str(exc)}}
                    )
                except (TypeError, ValueError) as exc:
                    self._respond(
                        400,
                        {"ok": False, "error": {"kind": "invalid_payload", "message": str(exc)}},
                    )
                except Exception as exc:  # keep the wire contract under store failures
                    self._respond(
                        500,
                        {"ok": False, "error": {"kind": "internal_error", "message": str(exc)}},
                    )

            def _respond(self, code: int, payload: Mapping[str, object]) -> None:
                data = json.dumps(payload, allow_nan=False, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self._server.server_address[1]

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def url(self) -> str:
        assert self._server is not None
        return f"http://{self.host}:{self._server.server_address[1]}"

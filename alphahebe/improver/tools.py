"""Agent-facing improver tools enforcing the shared contracts at execution.

The tool server is the one place where the improver's actions meet the PR #10
contracts: every observation, capability lookup, submission, status poll and
cancellation goes through here, so budgets are checked before execution,
submissions are deduplicated on ``(run_id, request_digest)`` and every decision
is journaled. Bindings (Pi extensions, fixtures) only translate transports;
they must not reimplement these rules.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

from alphahebe.improver.contracts import (
    IMPROVE_ACTIONS,
    DiagnosticRequest,
    ImprovementBudget,
    ImprovementJob,
    ImprovementPlan,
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
    """B-side execution integration point (fixtures today, Diana/Apollo later)."""

    def submit(self, plan: ImprovementPlan, job_id: str, run_id: str) -> ImprovementJob: ...

    def status(self, job_id: str) -> ImprovementJob: ...

    def cancel(self, job_id: str) -> ImprovementJob: ...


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
    """Campaign-level budget accounting across submitted jobs and turns."""

    def __init__(self, budget: ImprovementBudget) -> None:
        self._lock = threading.Lock()
        self._initial = budget
        self._usage: dict[str, int] = {
            name: 0
            for name in (
                "improver_calls",
                "diagnostics",
                "target_measurements",
                "optimizer_calls",
            )
        }
        self._training_steps = 0

    def check_submission(self, plan: ImprovementPlan) -> None:
        """Refuse a plan the remaining campaign budget cannot cover."""
        with self._lock:
            if self._usage["improver_calls"] >= self._initial.improver_calls:
                raise ToolError("budget_exhausted", "campaign improver-call budget is exhausted")
            if self._usage["target_measurements"] >= self._initial.target_measurements:
                raise ToolError("budget_exhausted", "campaign measurement budget is exhausted")
            assert plan.budget is not None
            if (
                plan.budget.target_measurements
                > self._initial.target_measurements - self._usage["target_measurements"]
            ):
                raise ToolError("budget_exhausted", "plan measurement budget exceeds what remains")
            if plan.budget.training_steps is not None and (
                self._initial.training_steps is not None
                and plan.budget.training_steps > self._initial.training_steps - self._training_steps
            ):
                raise ToolError("budget_exhausted", "plan training budget exceeds what remains")

    def record_usage(self, job: ImprovementJob) -> None:
        with self._lock:
            usage = job.usage
            for name in self._usage:
                value = getattr(usage, name)
                if value is not None:
                    self._usage[name] += value
            if usage.training_steps is not None:
                self._training_steps += usage.training_steps

    def charge_turn(self) -> None:
        with self._lock:
            self._usage["improver_calls"] += 1

    def check_diagnostics(self, request: object) -> None:
        from alphahebe.improver.contracts import DiagnosticRequest as _Request

        assert isinstance(request, _Request)
        with self._lock:
            if self._usage["diagnostics"] >= self._initial.diagnostics:
                raise ToolError("budget_exhausted", "campaign diagnostics budget is exhausted")

    def charge_diagnostic(self) -> None:
        with self._lock:
            self._usage["diagnostics"] += 1

    def snapshot(self) -> dict[str, int | None]:
        with self._lock:
            remaining = {name: self.remaining_locked(name) for name in self._usage}
            remaining["training_steps"] = (
                None
                if self._initial.training_steps is None
                else self._initial.training_steps - self._training_steps
            )
            return remaining

    def remaining_locked(self, name: str) -> int | None:
        cap = getattr(self._initial, name)
        return None if cap is None else cap - self._usage[name]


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
        guard: Callable[[str, Mapping[str, object]], None] | None = None,
        diagnostics: DiagnosticsSource | None = None,
    ) -> None:
        self.run_id = run_id
        self._observation_source = observation_source
        self._catalog = catalog
        self._jobs = jobs
        self._diagnostics = diagnostics
        self._ledger = CampaignLedger(budget)
        self._guard = guard
        self._lock = threading.Lock()
        self._jobs_index: dict[str, str] = {}
        self._request_index: dict[tuple[str, str], str] = {}
        self._journal_path = journal_dir / f"campaign-{run_id}.jsonl"
        journal_dir.mkdir(parents=True, exist_ok=True)
        self._sequence = 0
        self._journal_lock = threading.Lock()
        self.incumbent_version: str | None = None

    # -- journal -----------------------------------------------------------

    def journal(self, kind: str, payload: Mapping[str, object]) -> JournalEntry:
        with self._journal_lock:
            self._sequence += 1
            entry = JournalEntry(self.run_id, kind, payload, self._sequence)
            with self._journal_path.open("a", encoding="utf-8") as handle:
                handle.write(entry.to_json() + "\n")
            return entry

    def entries(self) -> tuple[JournalEntry, ...]:
        if not self._journal_path.exists():
            return ()
        records = []
        for line in self._journal_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                data = json.loads(line)
                records.append(
                    JournalEntry(data["run_id"], data["kind"], data["payload"], data["sequence"])
                )
        return tuple(records)

    # -- tools -------------------------------------------------------------

    def call(self, name: str, arguments: Mapping[str, object]) -> object:
        if name not in TOOL_NAMES:
            raise ToolError("unknown_tool", f"tool {name!r} is not registered")
        if self._guard is not None:
            self._guard(name, arguments)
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
        self._ledger.check_submission(plan)
        with self._lock:
            key = (self.run_id, plan.request_digest)
            existing = self._request_index.get(key)
            if existing is not None:
                self.journal(
                    "duplicate_submission",
                    {"job_id": existing, "request_digest": plan.request_digest},
                )
                return _record_dict(self._jobs.status(existing))
            job_id = f"job-{plan.request_digest[:12]}"
            self._request_index[key] = job_id
            self._jobs_index[job_id] = plan.request_digest
        job = self._jobs.submit(plan, job_id, self.run_id)
        self.journal(
            "submission_accepted",
            {
                "job_id": job.job_id,
                "request_digest": plan.request_digest,
                "plan_digest": plan.digest,
                "action": plan.action,
                "method": plan.method,
            },
        )
        return _record_dict(job)

    def _status(self, arguments: Mapping[str, object]) -> dict:
        job_id = arguments.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ToolError("invalid_arguments", "job_id must be a non-empty string")
        job = self._jobs.status(job_id)
        if job.status in {"succeeded", "failed", "cancelled", "uncertain"}:
            self._ledger.record_usage(job)
            if job.status == "succeeded" and job.outcome == "improved":
                assert job.effective_version_id is not None
                self.incumbent_version = job.effective_version_id
        self.journal(
            "status_served",
            {
                "job_id": job_id,
                "status": job.status,
                "outcome": job.outcome,
                "effective_version_id": job.effective_version_id,
            },
        )
        return _record_dict(job)

    def _cancel(self, arguments: Mapping[str, object]) -> dict:
        job_id = arguments.get("job_id")
        if not isinstance(job_id, str) or not job_id.strip():
            raise ToolError("invalid_arguments", "job_id must be a non-empty string")
        job = self._jobs.cancel(job_id)
        self.journal("cancel_requested", {"job_id": job_id, "status": job.status})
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
        except (TypeError, ValueError) as exc:
            raise ToolError("invalid_arguments", f"diagnostic payload is invalid: {exc}") from exc
        self._ledger.check_diagnostics(request)
        self.journal(
            "diagnostic_started",
            {
                "operation": request.operation,
                "request_digest": request.request_digest,
                "parent_version_id": request.parent_version_id,
            },
        )
        result = self._diagnostics.diagnose(request.operation, request.parameters)
        self._ledger.charge_diagnostic()
        self.journal(
            "diagnostic_completed",
            {"operation": request.operation, "valid": result.valid},
        )
        return _record_dict(result)

    def budget_snapshot(self) -> dict[str, int | None]:
        return self._ledger.snapshot()


def _record_dict(record: object) -> dict:
    return json.loads(json.dumps(asdict(record), allow_nan=False, default=str))


def _plan_from_arguments(arguments: Mapping[str, object]) -> ImprovementPlan:
    from alphahebe.improver.contracts import DataReference, ValidationPlan

    if not isinstance(arguments, dict):
        raise ToolError("invalid_arguments", "arguments must be an object")
    if arguments.get("action") not in IMPROVE_ACTIONS:
        raise ToolError(
            "invalid_submission",
            "only improvement actions are submitted; "
            "investigate/retain/stop are returned as decisions, not jobs",
        )
    fields = dict(arguments)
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
    except ToolError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise ToolError("invalid_arguments", f"plan payload is not contract-shaped: {exc}") from exc


@dataclass
class ToolServer:
    """Loopback HTTP transport for the tools; contract rules live in the backend."""

    backend: ImproverToolBackend
    host: str = "127.0.0.1"
    port: int = 0
    session_token: str = "improver-session"
    _server: ThreadingHTTPServer | None = field(default=None, init=False, repr=False)

    def start(self) -> int:
        backend = self.backend
        token = self.session_token

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence per-request stderr noise
                return

            def do_POST(self):  # noqa: N802 - stdlib handler naming
                if not self.path.startswith("/tool/"):
                    self._respond(404, {"ok": False, "error": "unknown route"})
                    return
                name = self.path.rsplit("/", 1)[-1]
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                if self.headers.get("X-Improver-Session") != token:
                    self._respond(403, {"ok": False, "error": "session token mismatch"})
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

            def _respond(self, code: int, payload: Mapping[str, object]) -> None:
                data = json.dumps(payload, allow_nan=False, default=str).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        thread.start()
        return self._server.server_address[1]

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def url(self) -> str:
        assert self._server is not None
        return f"http://{self.host}:{self._server.server_address[1]}"

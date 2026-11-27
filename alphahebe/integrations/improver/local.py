"""One local decision session over the canonical improver contract tools."""

from __future__ import annotations

import inspect
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

from alphacore.storage import FileLease

from alphahebe._internal.json_file import write_json
from alphahebe.optimization.lifecycle.contracts.runtime import ToolClient, TurnResult
from alphahebe.optimization.lifecycle.contracts.session import OptimizerTool
from alphahebe.runs.search_journal import SearchJournal

SYSTEM_PROMPT = (
    "You are the AlphaHebe improver agent. Follow the per-turn instructions "
    "exactly; they define the registered tools and the required JSON "
    "decision line."
)


def _schema(properties=None, required=()):
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_COUNT = {"type": "integer", "minimum": 0}
_PLAN = _schema(
    {
        "parent_version_id": {**_STRING, "description": "Exact target_version_id from observe."},
        "action": {"type": "string", "enum": ["improve_model", "improve_harness"]},
        "rationale": _STRING,
        "evidence_refs": {"type": "array", "items": _STRING},
        "method": {**_STRING, "description": "An available method returned by capabilities."},
        "configuration": {
            "type": "object",
            "description": "Fully resolved fields required by this method's configuration_schema.",
            "additionalProperties": True,
        },
        "budget": _schema(
            {
                "improver_calls": _COUNT,
                "wall_seconds": {"type": "number", "exclusiveMinimum": 0},
                "diagnostics": _COUNT,
                "target_measurements": _COUNT,
                "optimizer_calls": _COUNT,
                "training_steps": {"type": ["integer", "null"], "minimum": 0},
            },
            ("improver_calls", "wall_seconds"),
        ),
        "validation": _schema(
            {
                "measurement": {
                    **_STRING,
                    "description": "A permitted measurement from observe.",
                },
                "criteria": {"type": "object", "additionalProperties": True},
            },
            ("measurement",),
        ),
        "data_refs": {
            "type": "array",
            "items": _schema(
                {"ref": _STRING, "kind": _STRING, "detail": {"type": ["string", "null"]}},
                ("ref", "kind"),
            ),
        },
    },
    (
        "parent_version_id",
        "action",
        "rationale",
        "method",
        "configuration",
        "budget",
        "validation",
    ),
)
_SUBMIT = {
    **_schema(
        {
            "plan": _PLAN,
            "plan_json": {
                **_STRING,
                "description": "Legacy alternative: serialize the same flat plan object once.",
            },
        }
    ),
    "oneOf": [{"required": ["plan"]}, {"required": ["plan_json"]}],
}
_TOOLS = (
    ("observe", "Read current authorized measurements and evidence references.", _schema()),
    ("capabilities", "Read available methods and their exact prerequisites.", _schema()),
    (
        "submit",
        "Submit one complete ImprovementPlan in plan. Its fields are flat: do not nest another "
        "plan or decision inside it. Use only observed references and available capabilities. "
        "The backend validates the plan and owns admission; this tool supplies no missing fields.",
        _SUBMIT,
    ),
    (
        "status",
        "Read a submitted job, optionally waiting within the caller's bounded status interval. "
        "This never dispatches another job. Unknown outcomes remain unknown.",
        _schema({"job_id": _STRING}, ("job_id",)),
    ),
    (
        "cancel",
        "Request cancellation of the same owned job.",
        _schema({"job_id": _STRING}, ("job_id",)),
    ),
    (
        "diagnose",
        "Request one available diagnostic with explicit JSON parameters and budget.",
        _schema(
            {"operation": _STRING, "parameters_json": _STRING, "budget_json": _STRING},
            ("operation", "budget_json"),
        ),
    ),
)


def _object(text):
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class LocalImproverRuntime:
    """Single-use transport; the campaign backend remains the sole policy owner.

    A fresh path admits at most one model session, even after an exception or a
    missing final receipt. Reopening is for inspecting the retained journal;
    optimizer continuation is deliberately unsupported. Status waits only poll
    the requested job through the same backend. They do not consume another
    model turn or create authority to replay an uncertain submission.
    """

    supports_campaign_deadline = True

    def validate_campaign_deadline(self):
        durable = getattr(self.session, "run_durable", None)
        if not callable(durable) or "deadline" not in inspect.signature(durable).parameters:
            raise ValueError("Campaign decision session does not support a controller deadline")

    def __init__(
        self,
        session,
        journal_path: Path,
        *,
        timeout_seconds: float,
        journal_schema: str = "alphahebe.local-improver-session.v1",
        max_tool_calls: int = 32,
        status_wait_seconds: float = 0,
        poll_interval: float = 0.25,
    ):
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("A finite positive session timeout is required")
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        if (
            type(status_wait_seconds) not in (int, float)
            or not math.isfinite(status_wait_seconds)
            or status_wait_seconds < 0
            or type(poll_interval) not in (int, float)
            or not math.isfinite(poll_interval)
            or poll_interval <= 0
        ):
            raise ValueError("Status wait must be finite and nonnegative; polling must be positive")
        self.session = session
        self.journal_schema = journal_schema
        self.path = Path(journal_path)
        self.timeout_seconds = timeout_seconds
        self.max_tool_calls = max_tool_calls
        self.status_wait_seconds, self.poll_interval = status_wait_seconds, poll_interval

    def run_turn(self, instructions: str, tools: ToolClient, context: Mapping[str, object]):
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("Improver instructions must be nonempty")
        deadline = context.get("deadline")
        if deadline is not None:
            if type(deadline) not in (int, float) or not math.isfinite(deadline):
                raise ValueError("Campaign deadline must be a finite monotonic timestamp")
            self.validate_campaign_deadline()
            if deadline <= time.monotonic():
                raise TimeoutError("Campaign deadline expired before decision dispatch")
        identity = {
            "schema": self.journal_schema,
            "session": dict(self.session.identity),
            "instructions": instructions,
            "context": dict(context),
            "max_tool_calls": self.max_tool_calls,
            "timeout_seconds": self.timeout_seconds,
            "status_wait_seconds": self.status_wait_seconds,
            "poll_interval": self.poll_interval,
            "tools": [
                {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                    **({"strict_arguments": True} if name == "submit" else {}),
                }
                for name, description, schema in _TOOLS
            ],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLease.acquire(self.path.with_suffix(".lock")):
            # No resume flag: neither failure nor an absent completion permits
            # another model call. The backend separately owns job reconciliation.
            journal = SearchJournal(self.path, identity)
            events, calls = [], []
            turn_deadline = time.monotonic() + self.timeout_seconds
            if deadline is not None:
                turn_deadline = min(turn_deadline, deadline)
            fatal = []

            def emit(event):
                events.append(event)
                try:
                    write_json(self.path.with_suffix(".events.json"), events)
                except BaseException as error:
                    fatal.append(error)
                    raise

            def invoke(name, arguments):
                if fatal:
                    raise RuntimeError("Improver session has an unresolved transport failure")
                if time.monotonic() >= turn_deadline:
                    error = TimeoutError("Improver turn deadline expired")
                    fatal.append(error)
                    raise error
                if len(calls) >= self.max_tool_calls:
                    error = RuntimeError("Improver tool-call budget exhausted")
                    fatal.append(error)
                    raise error
                calls.append({"name": name, "arguments": arguments, "status_polls": 0})
                try:
                    if name == "submit":
                        if not isinstance(arguments, dict):
                            raise ValueError("Submit arguments must be an object")
                        if set(arguments) == {"plan"} and isinstance(arguments["plan"], dict):
                            arguments = arguments["plan"]
                        elif set(arguments) == {"plan_json"}:
                            arguments = _object(arguments["plan_json"])
                        else:
                            raise ValueError("Supply exactly one plan object or legacy plan_json")
                    elif name == "diagnose":
                        arguments = {
                            "operation": arguments["operation"],
                            "parameters": _object(arguments.get("parameters_json", "{}")),
                            "budget": _object(arguments["budget_json"]),
                        }
                except (ValueError, TypeError, KeyError) as error:
                    return {"error": {"kind": "invalid_arguments", "message": str(error)}}
                deadline = min(turn_deadline, time.monotonic() + self.status_wait_seconds)
                try:
                    while True:
                        result = tools.call(name, arguments)
                        if name == "status":
                            calls[-1]["status_polls"] += 1
                        remaining = deadline - time.monotonic()
                        if (
                            name != "status"
                            or not isinstance(result, Mapping)
                            or result.get("status") not in {"pending", "running", "uncertain"}
                            or remaining <= 0
                        ):
                            return result
                        time.sleep(min(self.poll_interval, remaining))
                except BaseException as error:
                    # Do not let Transport tool-error conversion hide a required
                    # persistence/dispatch failure and enable another effect.
                    fatal.append(error)
                    raise

            registered = [
                OptimizerTool(
                    name,
                    description,
                    schema,
                    lambda args, n=name: invoke(n, args),
                    strict_arguments=name == "submit",
                )
                for name, description, schema in _TOOLS
            ]

            def execute():
                settings = dict(
                    system_prompt=SYSTEM_PROMPT, skills=(), tools=registered, on_event=emit
                )
                if deadline is not None:
                    runner = self.session.run_durable
                    settings.update(
                        checkpoint=None,
                        on_checkpoint=lambda state: write_json(
                            self.path.with_suffix(".checkpoint.json"), state
                        ),
                        deadline=turn_deadline,
                    )
                else:
                    runner = self.session.run
                result = runner(
                    instructions,
                    **settings,
                )
                if fatal:
                    raise fatal[0]
                return {
                    "text": result.text,
                    "usage": result.usage,
                    "identity": result.identity,
                    "events": list(result.events),
                    "tool_calls": calls,
                }

            result = journal.call({"operation": "decision_session"}, execute)
            journal.complete(result)
            return TurnResult(result["text"])

"""One local Pi SDK decision session over the existing improver contract tools."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path

from alphacore.storage import FileLease

from alphahebe._internal.json_file import write_json
from alphahebe.improver.session import ToolClient, TurnResult
from alphahebe.integrations.improver_pi.runner import SYSTEM_PROMPT
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.optimizer.contracts import OptimizerTool
from alphahebe.runs.search_journal import SearchJournal


def _schema(properties=None, required=()):
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


_STRING = {"type": "string"}
_TOOLS = (
    ("observe", "Read current authorized measurements and evidence references.", _schema()),
    ("capabilities", "Read available methods and their exact prerequisites.", _schema()),
    (
        "submit",
        "Submit one complete improvement plan as a JSON object string. The backend owns admission.",
        _schema({"plan_json": _STRING}, ("plan_json",)),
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


class PiSdkRuntime:
    """Single-use transport; the campaign backend remains the sole policy owner.

    A fresh path admits at most one SDK session, even after an exception or a
    missing final receipt. Reopening is for inspecting the retained journal;
    optimizer continuation is deliberately unsupported. Status waits only poll
    the requested job through the same backend. They do not consume another
    model turn or create authority to replay an uncertain submission.
    """

    def __init__(
        self,
        config: PiOptimizerConfig,
        journal_path: Path,
        *,
        max_tool_calls: int = 32,
        status_wait_seconds: float = 0,
        poll_interval: float = 0.25,
        _session=None,
    ):
        if not isinstance(config, PiOptimizerConfig) or config.timeout_seconds is None:
            raise ValueError("A finite Pi session timeout is required")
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
        self.session = _session if _session is not None else PiOptimizerSession(config)
        self.path = Path(journal_path)
        self.timeout_seconds = config.timeout_seconds
        self.max_tool_calls = max_tool_calls
        self.status_wait_seconds, self.poll_interval = status_wait_seconds, poll_interval

    def run_turn(self, instructions: str, tools: ToolClient, context: Mapping[str, object]):
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("Improver instructions must be nonempty")
        identity = {
            "schema": "alphahebe.pi-improver-session.v1",
            "session": dict(self.session.identity),
            "instructions": instructions,
            "context": dict(context),
            "max_tool_calls": self.max_tool_calls,
            "timeout_seconds": self.timeout_seconds,
            "status_wait_seconds": self.status_wait_seconds,
            "poll_interval": self.poll_interval,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with FileLease.acquire(self.path.with_suffix(".lock")):
            # No resume flag: neither failure nor an absent completion permits
            # another model call. The backend separately owns job reconciliation.
            journal = SearchJournal(self.path, identity)
            events, calls = [], []
            turn_deadline = time.monotonic() + self.timeout_seconds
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
                        arguments = _object(arguments["plan_json"])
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
                    # Do not let SDK tool-error conversion hide a required
                    # persistence/dispatch failure and enable another effect.
                    fatal.append(error)
                    raise

            registered = [
                OptimizerTool(name, description, schema, lambda args, n=name: invoke(n, args))
                for name, description, schema in _TOOLS
            ]

            def execute():
                result = self.session.run(
                    instructions,
                    system_prompt=SYSTEM_PROMPT,
                    skills=(),
                    tools=registered,
                    on_event=emit,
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

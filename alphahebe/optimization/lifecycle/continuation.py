"""Restore controlled search decisions from receipts, not from model guesses.

Only successful tool transitions are replayed. Trial receipts restore budget
and lineage through the runner's explicit restore contract without execution.
An uncertain external dispatch needs its owner's reconciler; it is never
silently repeated or replaced with a score of zero.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace

from alphahebe._internal.json_file import digest
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionInterrupted
from alphahebe.runs.optimizer_checkpoint import OptimizerCheckpoint
from alphahebe.runs.search_journal import SearchJournal


class JournaledTrials:
    """Persist measurements; completed replay may only consume saved receipts."""

    def __init__(self, runner, adapter, journal, *, replay_only=False):
        self.runner, self.adapter, self.journal = runner, adapter, journal
        self._replay_only = replay_only

    @contextmanager
    def replay_completed(self):
        """Forbid new dispatches while rebuilding an already committed operation."""
        previous = self._replay_only
        self._replay_only = True
        try:
            yield
        finally:
            self._replay_only = previous

    def register_candidate(self, candidate, **kwargs):
        register = getattr(self.runner, "register_candidate", None)
        return register(candidate, **kwargs) if callable(register) else None

    def record_candidate_state(self, candidate_id, state):
        record = getattr(self.runner, "record_candidate_state", None)
        if callable(record):
            record(candidate_id, state)

    def record_candidate_rejection(self, *args):
        record = getattr(self.runner, "record_candidate_rejection", None)
        if callable(record):
            record(*args)

    @property
    def trials_used(self):
        return self.runner.trials_used

    def run(self, candidate, **kwargs):
        # A valid older journal prefix is not permission to repeat a completed
        # effect. Reject before SearchJournal appends a new pending dispatch.
        if self._replay_only and self.journal.cursor >= len(self.journal.state["calls"]):
            raise RuntimeError(
                "Optimizer replay is missing a committed measurement receipt; "
                "refusing to repeat trials"
            )
        request = {
            "artifact_digest": self.adapter.candidate_digest(candidate),
            **{key: asdict(value) if key == "batch" else value for key, value in kwargs.items()},
        }
        executed = False

        def execute():
            nonlocal executed
            executed = True
            return asdict(self.runner.run(candidate, **kwargs))

        def reconcile(saved_request):
            recover = getattr(self.runner, "reconcile_trial", None)
            if recover is None:
                return None
            result = recover(candidate, **kwargs)
            return (
                {"request": saved_request, "result": asdict(result)} if result is not None else None
            )

        raw = self.journal.call(request, execute, reconcile=reconcile)
        feedback = SearchTrialFeedback(**raw)
        if not executed:
            restore = getattr(self.runner, "restore_trial", None)
            if restore is None:
                raise RuntimeError(
                    "Interrupted search requires a runner with restore_trial; "
                    "refusing to repeat a completed measurement"
                )
            restored = restore(candidate, feedback=feedback, **kwargs)
            if digest(asdict(restored)) != digest(raw):
                raise ValueError("Restored trial differs from its committed receipt")
        return feedback


class OptimizerRecovery:
    """Own the boundary between controller receipts and runtime context."""

    def __init__(self, journal, identity, *, require_existing=False, session_retry_limit=3):
        path = journal.path.with_suffix(".checkpoint.json")
        if require_existing and not path.exists():
            raise RuntimeError(
                "Interrupted optimizer has no tool checkpoint; explicit reconciliation required"
            )
        self.checkpoint = OptimizerCheckpoint(path, identity, resume=path.exists())
        trials_path = journal.path.with_suffix(".trials.json")
        if self.checkpoint.operations and not trials_path.exists():
            raise RuntimeError(
                "Optimizer measurement journal is missing; refusing to repeat trials"
            )
        self.trials = SearchJournal(trials_path, identity, resume=trials_path.exists())
        self.delivery_cursor = 0
        self.session_retry_limit = session_retry_limit
        self.session_restarts = 0

    def restore(self, state):
        """Rebuild method state, including RNG draws, from completed commands."""
        handlers = {tool.name: tool.handler for tool in state.tools()}
        for operation in self.checkpoint.operations:
            request = operation["request"]
            if request["name"] not in handlers:
                raise ValueError("Checkpoint references a tool outside the current allowlist")
            replay_scope = (
                state.runner.replay_completed()
                if operation["status"] == "complete"
                else nullcontext()
            )
            with replay_scope:
                result = handlers[request["name"]](copy.deepcopy(request["arguments"]))
            if operation["status"] == "pending":
                self.checkpoint.complete_operation(operation["index"], result)
            elif digest(result) != digest(operation["result"]):
                raise ValueError("Tool replay differs from its committed result")
        if self.trials.cursor != len(self.trials.state["calls"]):
            raise ValueError("Optimizer measurement journal has calls outside its tool checkpoint")
        context = self.checkpoint.get_session_checkpoint()
        # A model snapshot may precede a committed tool result. Deliver that
        # receipt when the runtime reconstructs its missing tool acknowledgement.
        self.delivery_cursor = (
            context["controller_cursor"]
            if context is not None
            else sum(op["status"] == "complete" for op in self.checkpoint.operations)
        )

    def tools(self, state):
        return tuple(
            replace(tool, handler=self._handler(tool.name, tool.handler)) for tool in state.tools()
        )

    def _handler(self, name, handler):
        def call(arguments):
            request = {"name": name, "arguments": copy.deepcopy(arguments)}
            operations = self.checkpoint.operations
            if self.delivery_cursor < len(operations):
                saved = operations[self.delivery_cursor]
                if digest(saved["request"]) != digest(request):
                    raise ValueError("Resumed tool differs from its unacknowledged operation")
                if saved["status"] == "complete":
                    self.delivery_cursor += 1
                    return copy.deepcopy(saved["result"])
            index = self.checkpoint.begin_operation(request)
            result = handler(arguments)
            self.checkpoint.complete_operation(index, result)
            self.delivery_cursor = index + 1
            return result

        return call

    def run_session(self, session, prompt, *, system_prompt, skills, state, on_event):
        tools = self.tools(state)
        durable = getattr(session, "run_durable", None)
        if durable is not None:
            for attempt in range(self.session_retry_limit + 1):
                context = self.checkpoint.get_session_checkpoint()
                if context is not None:
                    self.delivery_cursor = context["controller_cursor"]
                try:
                    return durable(
                        prompt,
                        system_prompt=system_prompt,
                        skills=skills,
                        tools=tools,
                        checkpoint=context,
                        on_checkpoint=self._save_context,
                        on_event=on_event,
                    )
                except OptimizerSessionInterrupted as exc:
                    operations = self.checkpoint.operations
                    pending = operations and operations[-1]["status"] == "pending"
                    # An unfinished tool may have partially changed controller
                    # state. Only a fresh replay can safely reconcile its owner;
                    # do not dispatch it again against this same state object.
                    if pending or state.fatal is not None or attempt == self.session_retry_limit:
                        raise
                    self.session_restarts += 1
                    on_event(
                        {
                            "kind": "agent_session_retry",
                            "attempt": attempt + 1,
                            "error_type": type(exc).__name__,
                            "scope": "current_session_segment",
                        }
                    )
        # Other runtimes can still resume controller state. They must read the
        # explicit continuation prompt, not invent previous measurements.
        if self.checkpoint.operations:
            readable_state = any(tool.name == "read_state" for tool in tools)
            prompt += (
                "\nContinue from the committed controller state. "
                + (
                    "Call read_state first; "
                    if readable_state
                    else "Use the supplied phase handoff; "
                )
                + "resume pending work without repeating completed evaluations or proposals."
            )
        return session.run(
            prompt, system_prompt=system_prompt, skills=skills, tools=tools, on_event=on_event
        )

    def _save_context(self, context):
        # Completed controller effects can precede the runtime's tool ACK.
        # Preserve the delivery position across repeated interrupted resumes.
        self.checkpoint.save_session_checkpoint(
            {**context, "controller_cursor": self.delivery_cursor}
        )

    def complete_segment(self, result, *, transition=None):
        self.checkpoint.complete_segment(asdict(result), transition=transition)
        self.delivery_cursor = len(self.checkpoint.operations)

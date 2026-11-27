"""Journal the official controller decisions that cannot be replayed from scores."""

from __future__ import annotations

from dataclasses import asdict

from alphahebe.optimization.methods.text.aflow.upstream import AbortAFlowDispatch
from alphahebe.runs.errors import RunPersistenceError


def _call(journal, request, execute, *, reconcile=None):
    try:
        return journal.call(request, execute, reconcile=reconcile)
    except Exception as exc:
        # Upstream catches ordinary exceptions and proceeds to the next round.
        # Continuing after a journal conflict could dispatch new work out of order.
        raise AbortAFlowDispatch from RunPersistenceError(str(exc))


class JournaledAFlowModel:
    def __init__(self, model, journal, *, abandon_interrupted=False):
        self._model, self._journal = model, journal
        self._abandon_interrupted = abandon_interrupted

    def propose(self, messages):
        observed = getattr(self._model, "propose_observed_with_timeout", None)
        result = _call(
            self._journal,
            {"kind": "reflection", "messages": messages},
            lambda: (
                asdict(observed(messages, timeout_s=None))
                if observed
                else self._model.propose(messages)
            ),
            reconcile=self._reconcile,
        )
        return result["text"] if isinstance(result, dict) else result

    def _reconcile(self, request):
        if not self._abandon_interrupted:
            return None
        return {"request": request, "result": {"text": "", "outcome": "interrupted_dispatch"}}


class JournaledAFlowData:
    def __init__(self, upstream, journal):
        self._upstream, self._journal = upstream, journal

    def select_round(self, items):
        selected = _call(
            self._journal,
            {"kind": "select_round", "items": items},
            lambda: self._upstream.select_round(items),
        )
        if selected not in items:
            raise AbortAFlowDispatch from RunPersistenceError("AFlow selected an unknown round")
        return selected

    def __getattr__(self, name):
        return getattr(self._upstream, name)

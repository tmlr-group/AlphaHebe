"""Journal the official controller decisions that cannot be replayed from scores."""

from __future__ import annotations

from alphahebe.runs.errors import RunPersistenceError
from alphahebe.text_opt_methods.aflow.upstream import AbortAFlowDispatch


def _call(journal, request, execute):
    try:
        return journal.call(request, execute)
    except Exception as exc:
        # Upstream catches ordinary exceptions and proceeds to the next round.
        # Continuing after a journal conflict could dispatch new work out of order.
        raise AbortAFlowDispatch from RunPersistenceError(str(exc))


class JournaledAFlowModel:
    def __init__(self, model, journal):
        self._model, self._journal = model, journal

    def propose(self, messages):
        return _call(
            self._journal,
            {"kind": "reflection", "messages": messages},
            lambda: self._model.propose(messages),
        )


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

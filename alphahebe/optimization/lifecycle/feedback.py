"""Deliver one bounded diagnosis only to the optimizer's reflection model."""

from __future__ import annotations

from functools import wraps

from alphahebe.optimization.evidence.summary import OptimizationContext
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLM


class DiagnosisContextLLM:
    """Preserve model calls and budgets while adding an audited context message."""

    def __init__(self, model: MessageLLM, context: OptimizationContext) -> None:
        self._model = model
        self._context = context

    def propose(self, messages: list[dict[str, str]]) -> str:
        return self._model.propose(self._messages(messages))

    @property
    def run_identity(self):
        identity = getattr(self._model, "run_identity", None)
        if identity is None or self._context.diagnosis.status == "unavailable":
            return identity
        # Persisted GEPA/ComBEE runs must not resume with a different diagnosis
        # while claiming the same reflection-model condition.
        return {
            "model": identity,
            "diagnosis_adapter_version": 1,
            "context_sha256": self._context.diagnosis.text_sha256,
            "taxonomy_sha256": self._context.diagnosis.taxonomy_sha256,
        }

    def _messages(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self._context.diagnosis.status == "unavailable":
            return messages
        return [*messages, {"role": "user", "content": self._context.diagnosis.text}]

    def __getattr__(self, name: str):
        # Keep optional timeout, batch and observation capabilities intact.
        if name not in {
            "capabilities",
            "total_cost",
            "total_tokens_in",
            "total_tokens_out",
            "supports_cost_tracking",
            "propose_with_timeout",
            "propose_batch",
            "propose_batch_with_timeout",
            "propose_observed_with_timeout",
            "propose_batch_observed_with_timeout",
        }:
            raise AttributeError(name)
        member = getattr(self._model, name)
        if not name.startswith("propose"):
            return member

        @wraps(member)
        def call(messages, **kwargs):
            prepared = (
                [self._messages(item) for item in messages]
                if name.startswith("propose_batch")
                else self._messages(messages)
            )
            return member(prepared, **kwargs)

        return call

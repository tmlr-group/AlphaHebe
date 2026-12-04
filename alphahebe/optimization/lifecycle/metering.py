"""Apply the run owner's durable limits at actual optimizer transport calls."""

from functools import wraps


class BudgetedReflection:
    def __init__(self, model, ledger):
        self._model, self._ledger = model, ledger
        if ledger.budget.wall_seconds is not None and not callable(
            getattr(model, "propose_with_timeout", None)
        ):
            raise ValueError("Outer wall budget requires a timeout-capable reflection transport")

    def propose(self, messages):
        return self._call("propose", messages)

    def _call(self, name, messages, **kwargs):
        batch = name.startswith("propose_batch")
        if batch:
            messages = list(messages)
            if not messages:
                return []
        timed = name if name.endswith("with_timeout") else name + "_with_timeout"
        member = getattr(self._model, timed, None)
        if self._ledger.budget.wall_seconds is not None and not callable(member):
            raise ValueError("Outer wall budget requires a timeout-capable reflection transport")
        timeout = self._ledger.reserve(
            "reflection_calls", len(messages) if batch else 1, timeout_s=kwargs.get("timeout_s")
        )
        if callable(member) and timeout is not None:
            result = member(messages, timeout_s=timeout)
        else:
            result = getattr(self._model, name)(messages, **kwargs)
        self._ledger.remaining()
        return result

    def __getattr__(self, name):
        if name not in {
            "run_identity",
            "capabilities",
            "total_cost",
            "total_tokens_in",
            "total_tokens_out",
            "supports_cost_tracking",
            "close",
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
            return self._call(name, messages, **kwargs)

        return call


class BudgetedProposer:
    def __init__(self, proposer, ledger):
        self._proposer, self._ledger = proposer, ledger
        self.identity = proposer.identity
        if ledger.budget.wall_seconds is not None and not callable(
            getattr(proposer, "propose_with_timeout", None)
        ):
            raise ValueError("Outer wall budget requires a timeout-capable source proposer")

    def propose(self, request):
        timeout = self._ledger.reserve("proposer_calls")
        result = (
            self._proposer.propose(request)
            if timeout is None
            else self._proposer.propose_with_timeout(request, timeout_s=timeout)
        )
        self._ledger.remaining()
        return result

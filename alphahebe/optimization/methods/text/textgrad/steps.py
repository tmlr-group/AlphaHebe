"""Executable TextGrad graph, update and admission steps.

The native recipe and other prompt recipes can use these steps without invoking
an entire optimization loop. A pending forward graph belongs to one session and
one prompt value; consuming it twice or after an external edit is rejected. The
caller owns the TextGrad backward-engine scope and the existing compute meter.
There is deliberately no serialization/resume of an autograd graph.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import textgrad as tg
from textgrad.autograd import StringBasedFunction

from alphahebe.optimization.lifecycle.contracts.prompt import UnscorableTaskSample
from alphahebe.optimization.lifecycle.evaluation.prompt import PromptExample


@dataclass(frozen=True)
class ForwardBatch:
    """Ordered losses retain the actual question/response/prompt dependencies."""

    prompt: str
    losses: tuple[Any, ...]
    attempted: int
    invalid: int


@dataclass(frozen=True)
class PromptAdmission:
    """Internal keep-best decision, never an outer promotion decision."""

    text: str
    score: float
    accepted: bool


class _FullBackwardInput:
    """Change only the display of a loss input, not its autograd identity."""

    def __init__(self, variable):
        self.variable = variable

    def get_short_value(self, n_words_offset=10):
        return self.variable.get_value()

    def __getattr__(self, name):
        return getattr(self.variable, name)


class _FullInputLoss(StringBasedFunction):
    """Opt-in full question/program context in the original backward operation."""

    def backward(self, response, function_purpose, inputs, backward_engine):
        return super().backward(
            response,
            function_purpose,
            {key: _FullBackwardInput(value) for key, value in inputs.items()},
            backward_engine,
        )


class TextGradSteps:
    """One live graph owner; shared metered seams retain accounting authority."""

    def __init__(
        self, *, harness: Any, model: Any, optimizer: Any, full_backward_inputs: bool = False
    ) -> None:
        if not isinstance(full_backward_inputs, bool):
            raise TypeError("full_backward_inputs must be a boolean")
        self.harness = harness
        self.model = model
        self.optimizer = optimizer
        self.full_backward_inputs = full_backward_inputs
        self._pending: ForwardBatch | None = None
        self._stage = "ready"
        self._updated_prompt: str | None = None

    def forward(
        self,
        batch: Sequence[PromptExample],
        *,
        score_completion: Callable[[PromptExample, str], tuple[float, str]],
    ) -> ForwardBatch:
        """Execute the target and attach gold-free feedback to its real output.

        Invalid executions have no loss. Exceptions with unknown effects poison
        this session: callers must reconcile outside it, not silently rerun.
        """
        if self._stage != "ready":
            raise RuntimeError("TextGrad forward requires a fresh or completed step")
        self._stage = "failed"
        self.optimizer.zero_grad()
        losses = []
        invalid = 0
        for inst in batch:
            question = tg.Variable(
                str(inst["problem"]),
                requires_grad=False,
                role_description="question to the task language model",
            )
            try:
                response = self.model(question)
            except UnscorableTaskSample:
                invalid += 1
                continue

            def run_and_score(
                question: Any, prediction: Any, *, _inst: PromptExample = inst
            ) -> str:
                # Both variables remain explicit backward-context inputs.
                del question
                completion = prediction.value if hasattr(prediction, "value") else str(prediction)
                score, feedback = score_completion(_inst, completion)
                return f"score={score}: {feedback}"

            loss_type = _FullInputLoss if self.full_backward_inputs else StringBasedFunction
            loss_fn = loss_type(
                fn=run_and_score,
                function_purpose=(
                    "evaluate one QA response and report a higher-is-better "
                    "score with gold-free feedback"
                ),
            )
            losses.append(loss_fn(inputs={"question": question, "prediction": response}))
        result = ForwardBatch(str(self.harness.value), tuple(losses), len(batch), invalid)
        self._pending = result
        self._stage = "forward"
        return result

    def update(self, batch: ForwardBatch) -> str:
        """Aggregate once, backpropagate once, then apply the native TGD update."""
        if self._stage != "forward" or batch is not self._pending:
            raise ValueError("TextGrad update requires this session's unconsumed forward batch")
        if self.harness.value != batch.prompt:
            raise ValueError("TextGrad prompt changed after forward; graph cannot be reused")
        self._stage = "failed"
        self._pending = None
        if batch.losses:
            tg.sum(list(batch.losses)).backward()
            self.optimizer.step()
        self._updated_prompt = str(self.harness.value)
        self._stage = "updated"
        return self._updated_prompt

    def admit(self, *, candidate_score: float, incumbent: PromptAdmission) -> PromptAdmission:
        """Keep ties as the native implementation does; roll back regressions."""
        if self._stage != "updated":
            raise RuntimeError("TextGrad admission requires a completed update")
        if self.harness.value != self._updated_prompt:
            raise ValueError("TextGrad prompt changed after update; validation cannot be admitted")
        for score in (candidate_score, incumbent.score):
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                raise ValueError("TextGrad admission requires finite measured scores")
        self._stage = "failed"
        if candidate_score >= incumbent.score:
            result = PromptAdmission(str(self.harness.value), candidate_score, True)
        else:
            self.harness.set_value(incumbent.text)
            result = PromptAdmission(incumbent.text, incumbent.score, False)
        self._stage = "ready"
        self._updated_prompt = None
        return result

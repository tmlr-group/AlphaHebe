"""Live TextGrad graph steps reject stale, foreign and repeated updates."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("textgrad")

from alphahebe.optimization.methods.text.textgrad.steps import PromptAdmission, TextGradSteps


class Harness:
    def __init__(self):
        self.value = "baseline"

    def set_value(self, value):
        self.value = value


def session(model=None):
    return TextGradSteps(
        harness=Harness(),
        model=model,
        optimizer=SimpleNamespace(zero_grad=lambda: None, step=lambda: None),
    )


def test_empty_forward_can_only_be_consumed_once_and_by_owner():
    first, second = session(), session()
    forward = first.forward([], score_completion=lambda *_: (0.0, "unused"))
    with pytest.raises(ValueError, match="this session"):
        second.update(forward)
    assert first.update(forward) == "baseline"
    with pytest.raises(ValueError, match="unconsumed"):
        first.update(forward)


def test_external_prompt_edit_invalidates_pending_graph():
    steps = session()
    forward = steps.forward([], score_completion=lambda *_: (0.0, "unused"))
    steps.harness.set_value("external mutation")
    with pytest.raises(ValueError, match="changed after forward"):
        steps.update(forward)
    with pytest.raises(RuntimeError, match="completed step"):
        steps.forward([], score_completion=lambda *_: (0.0, "unused"))


def test_unknown_execution_failure_cannot_be_silently_retried():
    def fail(question):
        raise OSError("worker disappeared after dispatch")

    steps = session(model=fail)
    with pytest.raises(OSError, match="worker disappeared"):
        steps.forward([{"problem": "p", "gold": "g"}], score_completion=lambda *_: (0, ""))
    with pytest.raises(RuntimeError, match="fresh or completed"):
        steps.forward([], score_completion=lambda *_: (0.0, "unused"))


def test_invalid_execution_does_not_create_a_backward_loss():
    from alphahebe.optimization.lifecycle.contracts.prompt import UnscorableTaskSample

    def invalid(question):
        raise UnscorableTaskSample("timeout", "trace.json")

    steps = session(model=invalid)
    scored = []
    forward = steps.forward(
        [{"problem": "p", "gold": "g"}], score_completion=lambda *args: scored.append(args)
    )
    assert (forward.attempted, forward.invalid, forward.losses) == (1, 1, ())
    assert scored == []
    assert steps.update(forward) == "baseline"


def test_internal_admission_keeps_ties_and_restores_regressions():
    steps = session()
    steps.harness.set_value("candidate")
    steps.update(steps.forward([], score_completion=lambda *_: (0.0, "unused")))
    tied = steps.admit(candidate_score=0.5, incumbent=PromptAdmission("baseline", 0.5, True))
    assert tied == PromptAdmission("candidate", 0.5, True)
    steps.harness.set_value("regression")
    steps.update(steps.forward([], score_completion=lambda *_: (0.0, "unused")))
    rejected = steps.admit(candidate_score=0.4, incumbent=tied)
    assert rejected == PromptAdmission("candidate", 0.5, False)
    assert steps.harness.value == "candidate"


def test_admission_is_exactly_once_after_update():
    steps = session()
    incumbent = PromptAdmission("baseline", 1.0, True)
    with pytest.raises(RuntimeError, match="completed update"):
        steps.admit(candidate_score=1.0, incumbent=incumbent)
    forward = steps.forward([], score_completion=lambda *_: (0.0, "unused"))
    with pytest.raises(RuntimeError, match="completed update"):
        steps.admit(candidate_score=1.0, incumbent=incumbent)
    steps.update(forward)
    with pytest.raises(RuntimeError, match="completed step"):
        steps.forward([], score_completion=lambda *_: (0.0, "unused"))
    steps.admit(candidate_score=1.0, incumbent=incumbent)
    with pytest.raises(RuntimeError, match="completed update"):
        steps.admit(candidate_score=1.0, incumbent=incumbent)


def test_updated_prompt_cannot_change_before_admission():
    steps = session()
    steps.update(steps.forward([], score_completion=lambda *_: (0.0, "unused")))
    steps.harness.set_value("not validated")
    with pytest.raises(ValueError, match="changed after update"):
        steps.admit(candidate_score=1.0, incumbent=PromptAdmission("baseline", 1.0, True))


@pytest.mark.parametrize("full_inputs", [False, True])
def test_full_input_option_preserves_native_graph_and_seven_call_update(full_inputs):
    import textgrad as tg
    from textgrad.optimizer import TextualGradientDescent

    from alphahebe.optimization.methods.text.textgrad.optimizer import _ReflectionEngine

    calls = []

    class Reflection:
        def propose(self, messages):
            calls.append("\n".join(item["content"] for item in messages))
            return "<IMPROVED_VARIABLE>Updated solver prompt</IMPROVED_VARIABLE>"

    questions = [
        f"Task {i} " + "context " * 80 + f"QUESTION_MIDDLE_{i} " + "tail " * 80 for i in range(3)
    ]
    programs = [
        f"Program {i} " + "source " * 80 + f"PROGRAM_MIDDLE_{i} " + "tail " * 80 for i in range(3)
    ]

    class Cached:
        def __call__(self, question, **kwargs):
            return programs[questions.index(question)]

    engine = _ReflectionEngine(Reflection())
    harness = tg.Variable("Initial prompt", requires_grad=True, role_description="solver guidance")
    steps = TextGradSteps(
        harness=harness,
        model=tg.BlackboxLLM(engine=Cached(), system_prompt=harness),
        optimizer=TextualGradientDescent(parameters=[harness], engine=engine),
        full_backward_inputs=full_inputs,
    )
    singleton = tg.SingletonBackwardEngine()
    previous = singleton.get_engine()
    try:
        singleton.set_engine(engine, override=True)
        batch = steps.forward(
            [{"problem": question} for question in questions],
            score_completion=lambda *_: (1.49, "ORIGINAL_VERDICT"),
        )
        assert steps.update(batch) == "Updated solver prompt"
    finally:
        singleton.set_engine(previous, override=True)
    assert len(calls) == 7
    loss_calls = [call for call in calls if "ORIGINAL_VERDICT" in call]
    assert len(loss_calls) == 3
    for question, program in zip(questions, programs, strict=True):
        assert any(question in call and program in call for call in loss_calls) is full_inputs
        assert any(question in call and program in call for call in calls)
    assert len(harness.gradients) == 3

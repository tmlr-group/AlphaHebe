from hashlib import sha256

from alphahebe.optimization.evidence.summary import DiagnosisSummary, OptimizationContext
from alphahebe.optimization.lifecycle.feedback import DiagnosisContextLLM


def context(status="complete"):
    return OptimizationContext(
        DiagnosisSummary(
            status,
            "checked evidence",
            sha256(b"checked evidence").hexdigest(),
            "0" * 64,
            2,
            ("C.1",),
            ("one",),
        )
    )


def test_reflection_receives_context_without_mutating_callers_messages():
    class Model:
        def propose(self, messages):
            self.messages = messages
            return "candidate"

    model = Model()
    messages = [{"role": "user", "content": "improve seed"}]
    assert DiagnosisContextLLM(model, context()).propose(messages) == "candidate"
    assert len(messages) == 1
    assert model.messages[-1]["content"] == "checked evidence"


def test_disabled_diagnosis_preserves_the_original_request():
    class Model:
        def propose(self, messages):
            assert messages is original
            return "candidate"

    original = [{"role": "user", "content": "improve seed"}]
    DiagnosisContextLLM(Model(), context("unavailable")).propose(original)


def test_observed_batch_preserves_deadline_and_transport_observations():
    class Model:
        def propose_batch_observed_with_timeout(self, messages, *, timeout_s):
            assert timeout_s == 1.25
            assert all(item[-1]["content"] == "checked evidence" for item in messages)
            return ["observations preserved"]

    model = DiagnosisContextLLM(Model(), context())
    assert model.propose_batch_observed_with_timeout(
        [[{"role": "user", "content": "x"}]], timeout_s=1.25
    ) == ["observations preserved"]


def test_resume_identity_preserves_model_and_binds_diagnosis():
    class Model:
        run_identity = {"model": "test", "endpoint_sha256": "endpoint"}

    wrapped = DiagnosisContextLLM(Model(), context())
    assert wrapped.run_identity["model"] == Model.run_identity
    assert wrapped.run_identity["context_sha256"] == context().diagnosis.text_sha256
    disabled = DiagnosisContextLLM(Model(), context("unavailable"))
    assert disabled.run_identity == Model.run_identity

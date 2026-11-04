"""Workflow wrappers retain observed accounting, restart identity and deadlines."""

import json

import pytest

from alphahebe.runs.search_journal import SearchJournal
from alphahebe.search.compute import ComputeBudget, ComputeMeter
from alphahebe.search.prompt.metering import MeteredLLM
from alphahebe.search.sampling import MessageLLMResult
from alphahebe.text_opt_methods.gepa.workflow import _workflow_reflection as _WorkflowReflection


class ObservedReflection:
    def __init__(self):
        self.calls = []

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        self.calls.append((messages, timeout_s))
        return MessageLLMResult(
            "candidate",
            f"request-{len(self.calls)}",
            {"physical_attempts": 2, "usage": {"input_tokens": 13, "output_tokens": 7}},
        )

    def propose_batch_observed_with_timeout(self, messages, *, timeout_s):
        return [self.propose_observed_with_timeout(m, timeout_s=timeout_s) for m in messages]


@pytest.mark.parametrize("batch", [False, True])
def test_observed_reflection_matches_direct_meter_and_replays_without_calls(tmp_path, batch):
    messages = [{"role": "user", "content": "Improve the training candidate"}]
    model = ObservedReflection()
    budget = ComputeBudget()
    direct_meter = ComputeMeter(budget)
    direct = MeteredLLM(model, direct_meter, "reflection")
    journal_path = tmp_path / "calls.json"
    failures = []
    journal = SearchJournal(journal_path, {"budget": 1800})
    wrapped_meter = ComputeMeter(budget)
    wrapped = MeteredLLM(
        _WorkflowReflection(model, journal, failures, 1800), wrapped_meter, "reflection"
    )
    if batch:
        assert direct.propose_batch([messages, messages]) == wrapped.propose_batch(
            [messages, messages]
        )
    else:
        assert direct.propose(messages) == wrapped.propose(messages)
    assert wrapped.last_batch_observations() == direct.last_batch_observations()
    assert not failures
    assert wrapped_meter.audit() == direct_meter.audit()
    journal.finish()
    original = journal_path.read_bytes()
    saved = json.loads(original)["state"]["calls"][0]["result"]
    for record in saved if batch else [saved]:
        assert record["request_id"].startswith("request-")
        assert record["backend_metadata"]["usage"]["output_tokens"] == 7
    n_calls = len(model.calls)
    resumed = _WorkflowReflection(
        model, SearchJournal(journal_path, {"budget": 1800}, resume=True), [], 1800
    )
    # Dynamic remaining time differs, but the frozen run/call identity does not.
    if batch:
        observed = resumed.propose_batch_observed_with_timeout([messages, messages], timeout_s=3)
        assert [item.request_id for item in observed] == [r["request_id"] for r in saved]
    else:
        observed = resumed.propose_observed_with_timeout(messages, timeout_s=3)
        assert observed.request_id == saved["request_id"]
    resumed.journal.finish()
    assert len(model.calls) == n_calls
    assert journal_path.read_bytes() == original


def test_unobserved_transport_does_not_invent_accounting(tmp_path):
    class TextOnly:
        def propose(self, messages):
            return "candidate"

    wrapper = _WorkflowReflection(TextOnly(), SearchJournal(tmp_path / "calls", {}), [], 1)
    result = wrapper.propose_observed_with_timeout([], timeout_s=1)
    assert result.backend_metadata == {} and result.request_id == ""


def test_reflection_failure_keeps_unresolved_dispatch_blocked(tmp_path):
    class Broken:
        def propose_observed_with_timeout(self, messages, *, timeout_s):
            raise ConnectionError("transport interrupted")

    path = tmp_path / "calls"
    failures = []
    wrapper = _WorkflowReflection(Broken(), SearchJournal(path, {}), failures, 1)
    with pytest.raises(ConnectionError):
        wrapper.propose_with_timeout([], timeout_s=1)
    assert len(failures) == 1
    wrapper = _WorkflowReflection(ObservedReflection(), SearchJournal(path, {}, resume=True), [], 1)
    with pytest.raises(RuntimeError, match="unresolved"):
        wrapper.propose_with_timeout([], timeout_s=0.5)
    assert not wrapper.reflection.calls


def test_sequential_fallback_retains_partial_accounting_and_deadline(tmp_path):
    clock = [10.0]

    class SingleObserved:
        def __init__(self):
            self.timeouts = []

        def propose_observed_with_timeout(self, messages, *, timeout_s):
            self.timeouts.append(timeout_s)
            clock[0] += 0.4
            if len(self.timeouts) == 2:
                raise ConnectionError("second request failed")
            return MessageLLMResult("candidate", "fixture", {"physical_attempts": 2})

    model = SingleObserved()
    journal = SearchJournal(tmp_path / "calls", {})
    wrapper = _WorkflowReflection(model, journal, [], 1)
    assert not hasattr(wrapper, "propose_batch")
    meter = ComputeMeter(ComputeBudget(wall_time_s=1), now=lambda: clock[0])
    with pytest.raises(ConnectionError, match="second request"):
        MeteredLLM(wrapper, meter, "reflection").propose_batch([[], [], []])
    assert model.timeouts == pytest.approx([1.0, 0.6])
    assert meter.counts["reflection"] == 2
    outcomes = meter.audit()["outcomes"]["reflection"]
    assert outcomes["completed"] == 1 and outcomes["unknown"] == 1
    assert outcomes["undispatched"] == 1 and outcomes["known_physical_attempts"] == 2
    assert [r["status"] for r in journal.state["calls"]] == ["complete", "pending"]

"""Workflow wrappers retain observed accounting, restart identity and deadlines."""

import json
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.integrations.providers.openai import OpenAIMessageLLM
from alphahebe.optimization.lifecycle._internal.prompt_metering import MeteredLLM
from alphahebe.optimization.lifecycle.budget import ComputeBudget, ComputeMeter
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.methods.text.gepa.workflow import GEPAWorkflowOptimizer
from alphahebe.optimization.methods.text.gepa.workflow import (
    _workflow_reflection as _WorkflowReflection,
)
from alphahebe.runs.search_journal import SearchJournal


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
@pytest.mark.parametrize("wall_time_s", [1800, None])
def test_observed_reflection_matches_direct_meter_and_replays_without_calls(
    tmp_path, batch, wall_time_s
):
    messages = [{"role": "user", "content": "Improve the training candidate"}]
    model = ObservedReflection()
    budget = ComputeBudget(wall_time_s=wall_time_s)
    direct_meter = ComputeMeter(budget)
    direct = MeteredLLM(model, direct_meter, "reflection")
    journal_path = tmp_path / "calls.json"
    failures = []
    journal = SearchJournal(journal_path, {"budget": wall_time_s})
    wrapped_meter = ComputeMeter(budget)
    wrapped = MeteredLLM(
        _WorkflowReflection(model, journal, failures, wall_time_s), wrapped_meter, "reflection"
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
        model,
        SearchJournal(journal_path, {"budget": wall_time_s}, resume=True),
        [],
        wall_time_s,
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


@pytest.mark.parametrize("first_failure", ["truncated", "invalid_json"])
def test_real_gepa_json_workflow_retries_skips_and_advances_without_failure_pollution(
    tmp_path, monkeypatch, first_failure
):
    pytest.importorskip("gepa.optimize_anything")
    monkeypatch.chdir(tmp_path)
    replacement = "New guidance\n```cpp\nexample();\n```\nPreserve inner Markdown."
    replies = iter(
        (
            [
                ("length", "partial JSON"),
                ("length", "still partial JSON"),
            ]
            if first_failure == "truncated"
            else [("stop", "invalid JSON")]
        )
        + [
            ("length", "another partial"),
            ("stop", json.dumps({"prompt": replacement})),
        ]
    )
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        reason, text = next(replies)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=text))]
        )

    reflection = OpenAIMessageLLM(
        base_url="http://fixture.invalid/v1",
        model="fake-reflection",
        max_tokens=4096,
        request_timeout_s=900,
        response_format="json_object",
        enable_thinking=False,
        max_attempts_per_round=2,
        retry_max_tokens=8192,
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))),
    )

    class Trials:
        trials_used = 0

        def __init__(self):
            self.prompts = []

        def run(self, candidate, *, candidate_id, **kwargs):
            self.trials_used += 1
            self.prompts.append(candidate["prompt"])
            assert kwargs.get("timeout_s") is None
            return SimpleNamespace(
                candidate_id=candidate_id,
                score=0.3 if candidate["prompt"] == "seed" else 0.7,
            )

    trials = Trials()
    journal = SearchJournal(tmp_path / "method-calls.json", {"test": "json-workflow"})
    optimizer = GEPAWorkflowOptimizer(
        read_prompt=lambda candidate: candidate["prompt"],
        replace_prompt=lambda parent, prompt: {**parent, "prompt": prompt},
        candidate_digest=digest,
        reflection_llm=reflection,
        steps=2,
        compute_budget=ComputeBudget(
            task_calls=10, verify_calls=10, reflection_calls=2, wall_time_s=None
        ),
        optimizer_config={"reflection_strategy": "json_prompt"},
        journal=journal,
        run_identity={"test": "json-workflow"},
    )
    result = optimizer.optimize({"prompt": "seed"}, budget=TrialBudget(12), run_trial=trials)
    assert result.candidate_config == {"prompt": replacement}
    assert trials.prompts == ["seed", "seed", "seed", replacement, replacement]
    assert result.search_record["calls"] == {"task": 5, "reflection": 2, "verify": 5}
    assert [request["max_tokens"] for request in requests] == (
        [4096, 8192, 4096, 8192] if first_failure == "truncated" else [4096, 4096, 8192]
    )
    assert all(request["response_format"] == {"type": "json_object"} for request in requests)
    assert all(
        request["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
        for request in requests
    )
    assert all(0 < request["timeout"] <= 900 for request in requests)
    assert requests[-1]["timeout"] <= requests[-2]["timeout"]
    calls = journal.state["calls"]
    assert len(calls) == 2 and all(call["status"] == "complete" for call in calls)
    if first_failure == "truncated":
        assert calls[0]["result"]["text"] == ""
        assert calls[0]["result"]["backend_metadata"]["outcome"] == "no_proposal"
    else:
        assert calls[0]["result"]["text"] == "invalid JSON"
    assert len(calls[-1]["result"]["backend_metadata"]["attempts"]) == 2
    replay = SearchJournal(journal.path, {"test": "json-workflow"}, resume=True)
    assert replay.replay_result()["best"] == replacement


@pytest.mark.parametrize("strategy", ["default", "json_prompt"])
def test_real_gepa_skips_rejected_and_duplicate_mutations_without_scoring(
    tmp_path, monkeypatch, strategy
):
    pytest.importorskip("gepa.optimize_anything")
    monkeypatch.chdir(tmp_path)
    attempted = []

    class Reflection:
        replies = iter(["forbidden source", "weak edit", "weak edit", "better edit"])

        def propose(self, messages):
            attempted.append(messages)
            prompt = next(self.replies)
            return json.dumps({"prompt": prompt}) if strategy == "json_prompt" else prompt

    def replace_prompt(parent, prompt):
        if prompt == "forbidden source":
            raise CandidateValidationError("Instruction prose required")
        return {**parent, "prompt": prompt}

    class Trials:
        def __init__(self):
            self.prompts = []

        @property
        def trials_used(self):
            return len(self.prompts)

        def run(self, candidate, *, candidate_id, **kwargs):
            prompt = candidate["prompt"]
            self.prompts.append(prompt)
            cost = {"seed": 50, "weak edit": 60, "better edit": 35}[prompt]
            return SimpleNamespace(candidate_id=candidate_id, score=1 / cost, cost=cost)

    identity = {"test": "admission"}
    journal = SearchJournal(tmp_path / "method-calls.json", identity)
    optimizer = GEPAWorkflowOptimizer(
        read_prompt=lambda candidate: candidate["prompt"],
        replace_prompt=replace_prompt,
        candidate_digest=digest,
        reflection_llm=Reflection(),
        steps=4,
        compute_budget=ComputeBudget(task_calls=12, verify_calls=12, reflection_calls=4),
        optimizer_config={
            "objective": "Improve the measured route",
            "background": "Keep passages clear",
            **({} if strategy == "default" else {"reflection_strategy": strategy}),
        },
        journal=journal,
        run_identity=identity,
        feedback=lambda result: {"outcome_summary": {"absolute_cost": result.cost}},
    )
    trial_budget = TrialBudget(12)
    trials = Trials()
    result = optimizer.optimize({"prompt": "seed"}, budget=trial_budget, run_trial=trials)
    assert result.candidate_config == {"prompt": "better edit"}
    assert "forbidden source" not in trials.prompts
    assert trials.prompts.count("weak edit") == 1
    assert len(attempted) == 4
    assert "Improve the measured route" in json.dumps(attempted[0])
    assert "Keep passages clear" in json.dumps(attempted[0])
    assert "Instruction prose required" not in json.dumps(attempted[1])
    assert "Earlier search observations" not in json.dumps(attempted)
    assert [entry["status"] for entry in result.search_record["proposal_admission"]] == [
        "rejected",
        "admitted",
        "duplicate",
        "admitted",
    ]
    assert result.search_record["calls"]["verify"] == trials.trials_used
    assert {
        "prompt": "forbidden source",
        "status": "rejected",
        "reason": "Instruction prose required",
    } in (result.search_record["proposal_admission"])

    optimizer.journal = SearchJournal(journal.path, identity, resume=True)
    replay_trials = Trials()
    replay = optimizer.optimize({"prompt": "seed"}, budget=trial_budget, run_trial=replay_trials)
    assert replay == result
    assert replay_trials.prompts == trials.prompts
    assert len(attempted) == 4


def test_reflection_preserves_complete_task_program_without_added_history(tmp_path):
    problem = "public task " + "p" * 4000 + " TASK_END"
    source = "program " + "s" * 7000 + " PROGRAM_END"
    edit = "guidance " + "g" * 2000 + " PROMPT_END"
    requests = []

    class Model:
        def propose(self, messages):
            requests.append(messages)
            return "```\n" + (edit if len(requests) == 1 else "next edit") + "\n```"

    class Trials:
        trials_used = 0

        def run(self, candidate, *, candidate_id, timeout_s=None):
            from alphahebe.optimization.evidence.search import SearchTrialFeedback

            return SearchTrialFeedback(
                candidate_id,
                digest(candidate),
                0 if candidate == "seed" else 1,
                diagnostics={
                    "traces": [
                        {
                            "problem": problem + "\nSOLVER_INPUT_FOR_" + candidate,
                            "predicted": source + "\nOUTPUT_FOR_" + candidate,
                        }
                    ]
                },
            )

    optimizer = GEPAWorkflowOptimizer(
        read_prompt=lambda candidate: candidate,
        replace_prompt=lambda _, prompt: prompt,
        candidate_digest=digest,
        reflection_llm=Model(),
        steps=2,
        task_input=problem,
        compute_budget=ComputeBudget(task_calls=8, verify_calls=8, reflection_calls=2),
        feedback=lambda evidence: evidence.diagnostics,
    )
    optimizer.optimize("seed", budget=TrialBudget(8), run_trial=Trials())
    assert len(requests) == 2
    for request in requests:
        serialized = json.dumps(request)
        assert "TASK_END" in serialized and "PROGRAM_END" in serialized
        assert "## Input\\nEvaluate the bound" not in serialized
    assert "PROMPT_END" in requests[1][-1]["content"]
    assert all(len(request) == 1 for request in requests)
    assert "Earlier search observations" not in json.dumps(requests)

    assert "SOLVER_INPUT_FOR_seed" in json.dumps(requests[0])
    assert "SOLVER_INPUT_FOR_seed" not in json.dumps(requests[1])
    assert "OUTPUT_FOR_seed" not in json.dumps(requests[1])

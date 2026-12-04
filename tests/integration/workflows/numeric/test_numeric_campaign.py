"""Composition measures actual artifacts; the session fixture chooses its actions."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from alphacore.storage import FileLease, LeaseBusyError

from alphahebe._internal.json_file import digest
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.integrations.providers.bounded_chat import ChatOptimizerConfig
from alphahebe.optimization.lifecycle.contracts.improvement import ImprovementBudget
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.runs import RunRepository
from alphahebe.runs.jobs import JobRecord
from alphahebe.workflows.numeric import campaign
from alphahebe.workflows.numeric.campaign import read_numeric_campaign, run_numeric_campaign
from alphahebe.workflows.numeric.objective import configuration_adapter


class Decision:
    identity = {"provider": "explicit-decision-fixture"}

    def __init__(self, choose=None):
        self.choose = choose
        self.calls = 0

    def run_durable(self, prompt, *, deadline, tools, **kwargs):
        import time

        assert deadline > time.monotonic()
        return self.run(prompt, tools=tools, **kwargs)

    def run(self, prompt, *, tools, **kwargs):
        self.calls += 1
        tools = {tool.name: tool.handler for tool in tools}
        if self.choose:
            self.choose(tools)
        return OptimizerSessionResult(
            '{"action":"retain","rationale":"actual observation","evidence_refs":[]}',
            {},
            (),
            self.identity,
        )


@pytest.fixture(params=["pi", "bounded-chat"])
def setup(tmp_path, request):
    repository = RunRepository(tmp_path / "history")
    repository.create_run("campaign", {})
    parent = configuration_adapter(repository, "campaign").seed(
        {"name": "numeric-demo", "version": "1", "config": {"x": 0}}
    )
    decision = PiOptimizerConfig(
        provider="local",
        model="fixture",
        base_url="http://127.0.0.1:1/v1",
        api_key_env="ALPHAHEBE_TEST_LOCAL_KEY",
        timeout_seconds=15,
    )
    args = dict(
        optimizer=replace(decision, isolate_process_group=False),
        decision=(
            ChatOptimizerConfig(
                model="fixture",
                base_url=decision.base_url,
                tokenizer_path=tmp_path / "tokenizer",
                context_window=8192,
                timeout_seconds=15,
            )
            if request.param == "bounded-chat"
            else decision
        ),
        output=tmp_path / "campaign",
        budget=ImprovementBudget(
            improver_calls=1,
            optimizer_calls=1,
            wall_seconds=30,
            target_measurements=10,
            training_steps=0,
        ),
    )
    return repository, parent, args


def test_initial_measurement_is_counted_and_reopen_never_dispatches(setup, monkeypatch):
    repository, parent, args = setup
    calls = []
    measure = campaign.executor()

    def executor():
        def execute(*a, **kw):
            calls.append(kw["execution_id"])
            return measure(*a, **kw)

        return execute

    monkeypatch.setattr(campaign, "executor", executor)

    def choose(tools):
        assert tools["observe"]({})["measured"] == {"objective": 14}
        assert tools["capabilities"]({})

    session = Decision(choose)
    result = run_numeric_campaign(
        repository, "campaign", parent.version_id, **args, _decision_session=session
    )
    assert calls == ["campaign/initial"]
    assert result["initial_measurements"] == 1
    assert result["job_budget_remaining"]["target_measurements"] == 9
    assert result["jobs"] == [] and result["state"]["terminal"] == "retain"
    before = (args["output"] / "campaign.json").read_bytes()
    assert read_numeric_campaign(args["output"])["terminal"]["observation"]["measured"] == {
        "objective": 14
    }
    with pytest.raises(FileExistsError):
        run_numeric_campaign(
            repository, "campaign", parent.version_id, **args, _decision_session=session
        )
    assert calls == ["campaign/initial"] and session.calls == 1
    assert (args["output"] / "campaign.json").read_bytes() == before


def test_failed_initial_measurement_remains_pending_and_never_calls_model(setup, monkeypatch):
    repository, parent, args = setup

    def fail(*a, **kw):
        raise OSError("original measurement failed")

    monkeypatch.setattr(campaign, "executor", lambda: fail)
    session = Decision()
    with pytest.raises(OSError, match="original"):
        run_numeric_campaign(
            repository, "campaign", parent.version_id, **args, _decision_session=session
        )
    saved = read_numeric_campaign(args["output"])
    assert saved["calls"][0]["status"] == "pending" and "terminal" not in saved
    with pytest.raises(FileExistsError):
        run_numeric_campaign(
            repository, "campaign", parent.version_id, **args, _decision_session=session
        )
    assert session.calls == 0


def test_same_run_lease_prevents_second_campaign_before_output_or_measurement(setup):
    repository, parent, args = setup
    lock = repository.root / "numeric-campaign-owners" / (digest("campaign") + ".lock")
    lock.parent.mkdir()
    with FileLease.acquire(lock):
        with pytest.raises(LeaseBusyError):
            run_numeric_campaign(
                repository, "campaign", parent.version_id, **args, _decision_session=Decision()
            )
    assert not args["output"].exists()


def test_runtime_failure_does_not_become_successful_campaign_or_retry(setup):
    repository, parent, args = setup

    def choose(tools):
        raise OSError("original model failed")

    session = Decision(choose)
    with pytest.raises(RuntimeError, match="decision session failed"):
        run_numeric_campaign(
            repository, "campaign", parent.version_id, **args, _decision_session=session
        )
    assert session.calls == 1
    saved = read_numeric_campaign(args["output"])
    assert "terminal" not in saved
    assert saved["calls"][-1]["result"]["errors"]
    assert json.loads((args["output"] / "cleanup.json").read_text()) == {"jobs": []}


def test_corrupt_read_refuses_without_executing(setup):
    repository, parent, args = setup
    run_numeric_campaign(
        repository, "campaign", parent.version_id, **args, _decision_session=Decision()
    )
    path = args["output"] / "campaign.json"
    saved = json.loads(path.read_text())
    saved["state"]["terminal"]["observation"]["measured"]["objective"] = 0
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="digest"):
        read_numeric_campaign(args["output"])


def test_drain_attempts_other_owned_jobs_after_one_unreadable_record():
    backend = SimpleNamespace(
        entries=lambda: [
            SimpleNamespace(kind="submission_intent", payload={"job_id": name})
            for name in ("broken", "live")
        ]
    )
    job = JobRecord("live", "run", "a" * 64, "b" * 64, {}, {"version": "test"})
    cancelled = []

    def status(name):
        if name == "broken":
            raise OSError("unreadable original record")
        return job

    def cancel(name):
        cancelled.append(name)
        return replace(job, state="cancelled", receipt={"owned": True}, cleanup_confirmed=True)

    rows = campaign._drain(backend, SimpleNamespace(status=status, cancel=cancel))
    assert cancelled == ["live"]
    assert not rows[0]["cleanup_confirmed"] and "unreadable" in rows[0]["error"]
    assert rows[1]["cleanup_confirmed"]


def test_real_owned_job_is_measured_before_the_next_session_action(setup, tmp_path):
    repository, parent, args = setup
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    source = fixture / "session.py"
    source.write_bytes((Path(__file__).parents[3] / "fixtures/numeric_session.py").read_bytes())
    (fixture / "options.json").write_text('{"mode":"complete"}')
    observed = []

    def choose(tools):
        before = tools["observe"]({})
        assert before["measured"] == {"objective": 14}
        plan = {
            "action": "improve_harness",
            "parent_version_id": before["target_version_id"],
            "rationale": "Compare the current measured objective",
            "method": "numeric-configuration",
            "evidence_refs": [before["target_version_id"]],
            "configuration": {"seed": 0, "timeout_seconds": 15},
            "budget": {
                "improver_calls": 1,
                "optimizer_calls": 1,
                "wall_seconds": 15,
                "target_measurements": 9,
                "training_steps": 0,
            },
            "validation": {
                "measurement": "objective",
                "criteria": {"direction": "minimize", "comparison": "strict"},
            },
        }
        submitted = tools["submit"]({"plan_json": json.dumps(plan)})
        assert submitted.get("error") is None, submitted
        status = tools["status"]({"job_id": submitted["job_id"]})
        assert status["status"] == "succeeded", status
        after = tools["observe"]({})
        assert after["measured"] == {"objective": 10}
        assert after["target_version_id"] != before["target_version_id"]
        observed.append((before, status, after))

    result = run_numeric_campaign(
        repository,
        "campaign",
        parent.version_id,
        **args,
        _decision_session=Decision(choose),
        _optimizer_session_factory=str(source) + ":create",
    )
    assert len(observed) == 1
    assert len(result["jobs"]) == 1 and result["jobs"][0]["cleanup_confirmed"]
    assert result["observation"]["measured"] == {"objective": 10}
    assert (fixture / "calls").read_text() == "optimizer\n"

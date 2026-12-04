"""The standalone SDK transport never owns job policy or silently retries work."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from alphacore.storage import FileLease, LeaseBusyError

from alphahebe.integrations.improver import local as local
from alphahebe.integrations.improver.pi import PiSdkRuntime
from alphahebe.integrations.pi import PiOptimizerConfig
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult


class Session:
    identity = {"provider": "test-explicit-session"}

    def __init__(self, execute):
        self.execute = execute
        self.calls = 0

    def run(self, prompt, **kwargs):
        self.calls += 1
        assert kwargs["skills"] == ()
        assert {t.name for t in kwargs["tools"]} == {
            "observe",
            "capabilities",
            "submit",
            "status",
            "cancel",
            "diagnose",
        }
        self.execute({t.name: t.handler for t in kwargs["tools"]}, kwargs["on_event"])
        return OptimizerSessionResult(
            '{"action":"retain","rationale":"measured","evidence_refs":["receipt"]}',
            {"input": 17},
            (),
            self.identity,
        )


class Client:
    def __init__(self):
        self.calls = []

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return {"status": "succeeded", "measurement_refs": ["actual-receipt"]}


def runtime(tmp_path, execute, **options):
    session = Session(execute)
    return PiSdkRuntime(
        PiOptimizerConfig(provider="fixture", model="fixture", api_key_env="LOCAL_TEST_KEY"),
        tmp_path / "turn.json",
        _session=session,
        **options,
    ), session


def test_campaign_deadline_reaches_durable_session_before_model_dispatch(tmp_path):
    import time

    runner, session = runtime(tmp_path, lambda tools, emit: None)
    observed = []

    def run_durable(prompt, *, deadline, on_checkpoint, checkpoint, **kwargs):
        observed.append(deadline)
        assert checkpoint is None
        on_checkpoint({"reserved": True})
        return session.run(prompt, **kwargs)

    session.run_durable = run_durable
    deadline = time.monotonic() + 1
    runner.run_turn("Bounded decision", Client(), {"deadline": deadline})
    assert observed == [deadline]
    assert json.loads((tmp_path / "turn.checkpoint.json").read_text()) == {"reserved": True}


def test_campaign_refuses_session_that_cannot_enforce_invocation_deadline(tmp_path):
    import time

    runner, session = runtime(tmp_path, lambda tools, emit: None)
    with pytest.raises(ValueError, match="controller deadline"):
        runner.run_turn("Bounded decision", Client(), {"deadline": time.monotonic() + 1})
    assert session.calls == 0
    assert not (tmp_path / "turn.json").exists()


@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("observe", {}, {}),
        ("capabilities", {}, {}),
        ("submit", {"plan_json": '{"action":"improve_harness"}'}, {"action": "improve_harness"}),
        ("submit", {"plan": {"action": "improve_harness"}}, {"action": "improve_harness"}),
        ("status", {"job_id": "same"}, {"job_id": "same"}),
        ("cancel", {"job_id": "same"}, {"job_id": "same"}),
        (
            "diagnose",
            {"operation": "inspect", "budget_json": '{"diagnostics":1}'},
            {"operation": "inspect", "parameters": {}, "budget": {"diagnostics": 1}},
        ),
    ],
)
def test_six_tools_forward_to_canonical_client_and_retain_receipt(tmp_path, name, args, expected):
    client = Client()

    def execute(tools, emit):
        assert tools[name](args)["measurement_refs"] == ["actual-receipt"]
        emit({"type": "observed"})

    runner, session = runtime(tmp_path, execute)
    result = runner.run_turn("Choose from actual measurements", client, {"version": "v1"})
    assert client.calls == [(name, expected)]
    assert '"retain"' in result.final_text
    saved = json.loads((tmp_path / "turn.json").read_text())["state"]
    assert saved["calls"][0]["status"] == "complete"
    assert saved["terminal"]["usage"] == {"input": 17}
    assert saved["terminal"]["tool_calls"][0]["name"] == name
    assert json.loads((tmp_path / "turn.events.json").read_text()) == [{"type": "observed"}]
    for current in (runner, runtime(tmp_path, execute)[0]):
        with pytest.raises(FileExistsError):
            current.run_turn("Choose from actual measurements", client, {})
    assert session.calls == 1 and len(client.calls) == 1


def test_pending_status_waits_only_for_the_same_job_and_counts_internal_reads(tmp_path):
    rows = iter([{"status": "uncertain"}, {"status": "running"}, {"status": "succeeded"}])
    calls = []

    def call(name, args):
        calls.append((name, args))
        return next(rows)

    def execute(tools, emit):
        assert tools["status"]({"job_id": "original"}) == {"status": "succeeded"}

    runner, _ = runtime(tmp_path, execute, status_wait_seconds=1, poll_interval=0.001)
    runner.run_turn("Read original job", SimpleNamespace(call=call), {})
    assert calls == [("status", {"job_id": "original"})] * 3
    saved = json.loads((tmp_path / "turn.json").read_text())["state"]["terminal"]
    assert saved["tool_calls"][0]["status_polls"] == 3


def test_status_deadline_returns_unknown_without_dispatch(tmp_path, monkeypatch):
    clock = iter([10, 10, 10, 11])
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    calls = []

    def call(name, args):
        calls.append(name)
        return {"status": "uncertain"}

    runner, _ = runtime(
        tmp_path, lambda tools, emit: tools["status"]({"job_id": "same"}), status_wait_seconds=0.5
    )
    runner.run_turn("Read original job", SimpleNamespace(call=call), {})
    assert calls == ["status"]


def test_failed_transport_is_not_retried_by_a_second_turn_or_reopened_runtime(tmp_path):
    error = OSError("lost model response")

    def execute(tools, emit):
        raise error

    runner, session = runtime(tmp_path, execute)
    with pytest.raises(OSError) as caught:
        runner.run_turn("Decide", Client(), {})
    assert caught.value is error
    for current in (runner, runtime(tmp_path, execute)[0]):
        with pytest.raises(FileExistsError):
            current.run_turn("Decide", Client(), {})
    assert session.calls == 1
    state = json.loads((tmp_path / "turn.json").read_text())["state"]
    assert state["calls"][0]["status"] == "pending" and "terminal" not in state


def test_tool_persistence_failure_remains_fatal_even_if_sdk_catches_it(tmp_path):
    error = OSError("dispatch receipt unavailable")
    attempts = []

    def call(name, args):
        attempts.append(name)
        raise error

    def execute(tools, emit):
        with pytest.raises(OSError):
            tools["submit"]({"plan_json": "{}"})
        with pytest.raises(RuntimeError, match="unresolved"):
            tools["submit"]({"plan_json": "{}"})

    runner, _ = runtime(tmp_path, execute)
    with pytest.raises(OSError) as caught:
        runner.run_turn("Decide", SimpleNamespace(call=call), {})
    assert caught.value is error and attempts == ["submit"]


def test_event_write_failure_cannot_be_hidden_by_sdk(tmp_path, monkeypatch):
    error = OSError("event persistence failed")

    def fail(*args):
        raise error

    monkeypatch.setattr(local, "write_json", fail)

    def execute(tools, emit):
        with pytest.raises(OSError):
            emit({"type": "event"})
        with pytest.raises(RuntimeError, match="unresolved"):
            tools["observe"]({})

    runner, _ = runtime(tmp_path, execute)
    client = Client()
    with pytest.raises(OSError) as caught:
        runner.run_turn("Decide", client, {})
    assert caught.value is error and not client.calls


def test_tool_budget_refuses_before_additional_effect(tmp_path):
    def execute(tools, emit):
        tools["observe"]({})
        with pytest.raises(RuntimeError, match="budget"):
            tools["submit"]({"plan_json": "{}"})

    runner, _ = runtime(tmp_path, execute, max_tool_calls=1)
    client = Client()
    with pytest.raises(RuntimeError, match="budget"):
        runner.run_turn("Decide", client, {})
    assert client.calls == [("observe", {})]


def test_malformed_model_json_is_structured_error_without_dispatch(tmp_path):
    def execute(tools, emit):
        for payload in ("[1]", "bad"):
            assert tools["submit"]({"plan_json": payload})["error"]["kind"] == "invalid_arguments"
        tools["observe"]({})

    runner, _ = runtime(tmp_path, execute)
    client = Client()
    runner.run_turn("Decide", client, {})
    assert client.calls == [("observe", {})]


@pytest.mark.parametrize(
    "arguments",
    [None, [], {}, {"plan": []}, {"plan": {}, "plan_json": "{}"}, {"plan": {}, "extra": 1}],
)
def test_ambiguous_or_nonobject_plan_is_refused_before_dispatch(tmp_path, arguments):
    client = Client()

    def execute(tools, emit):
        assert tools["submit"](arguments)["error"]["kind"] == "invalid_arguments"

    runner, _ = runtime(tmp_path, execute)
    runner.run_turn("Decide from evidence", client, {})
    assert client.calls == []


def test_structured_and_legacy_plans_reach_same_real_contract_without_autofill(tmp_path):
    from alphahebe.optimization.lifecycle.admission import ToolError, _plan_from_arguments

    plan = {
        "parent_version_id": "observed-version",
        "action": "improve_harness",
        "rationale": "Measured objective permits a bounded comparison.",
        "evidence_refs": ["observed-version"],
        "method": "declared-method",
        "configuration": {"seed": 0, "timeout_seconds": 60},
        "budget": {"improver_calls": 1, "wall_seconds": 60, "optimizer_calls": 1},
        "validation": {"measurement": "objective", "criteria": {"direction": "minimize"}},
    }
    admitted = []

    def call(name, arguments):
        assert name == "submit"
        try:
            value = _plan_from_arguments(arguments)
        except ToolError as error:
            return {"error": {"message": str(error)}}
        admitted.append(value)
        return {"request_digest": value.request_digest}

    def execute(tools, emit):
        first = tools["submit"]({"plan": plan})
        assert first == tools["submit"]({"plan_json": json.dumps(plan)})
        missing = {key: value for key, value in plan.items() if key != "budget"}
        assert "error" in tools["submit"]({"plan": missing})
        # A decision wrapped around a nested plan is not repaired into a job.
        assert "error" in tools["submit"]({"plan": {"action": "improve_harness", "plan": plan}})

    runner, _ = runtime(tmp_path, execute)
    runner.run_turn("Choose using the declared capabilities", SimpleNamespace(call=call), {})
    assert len(admitted) == 2 and admitted[0] == admitted[1]
    assert dict(admitted[0].configuration) == plan["configuration"]
    assert admitted[0].parent_version_id == plan["parent_version_id"]


def test_session_identity_retains_the_actual_tool_contracts(tmp_path):
    class RecordingSession(Session):
        def run(self, prompt, **kwargs):
            self.offered = [
                {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    **({"strict_arguments": True} if t.strict_arguments else {}),
                }
                for t in kwargs["tools"]
            ]
            return super().run(prompt, **kwargs)

    session = RecordingSession(lambda *args: None)
    runner = PiSdkRuntime(
        PiOptimizerConfig(provider="fixture", model="fixture", api_key_env="LOCAL_TEST_KEY"),
        tmp_path / "turn.json",
        _session=session,
    )
    runner.run_turn("Decide", Client(), {})
    saved = json.loads((tmp_path / "turn.json").read_text())["state"]
    assert saved["identity"]["tools"] == session.offered
    assert [tool["name"] for tool in session.offered if tool.get("strict_arguments")] == ["submit"]


def test_lease_refuses_concurrent_session_before_model(tmp_path):
    runner, session = runtime(tmp_path, lambda *args: None)
    with FileLease.acquire(tmp_path / "turn.lock"):
        with pytest.raises(LeaseBusyError):
            runner.run_turn("Decide", Client(), {})
    assert session.calls == 0 and not (tmp_path / "turn.json").exists()


def test_standalone_import_does_not_load_diana_apollo_or_training():
    code = """
import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        forbidden = {'alphadiana', 'alphaapollo', 'torch', 'transformers', 'examples'}
        assert name.split('.')[0] not in forbidden, name
sys.meta_path.insert(0,Block())
from alphahebe.integrations.improver.pi import PiSdkRuntime
assert callable(PiSdkRuntime)
assert 'alphahebe.integrations.improver.runner' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_wait_cannot_extend_original_turn_budget(tmp_path, monkeypatch):
    clock = iter([10, 609, 609, 610, 610])
    monkeypatch.setattr(local, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    calls = []

    def call(name, args):
        calls.append(name)
        return {"status": "uncertain"}

    def execute(tools, emit):
        assert tools["status"]({"job_id": "same"}) == {"status": "uncertain"}
        with pytest.raises(TimeoutError, match="deadline"):
            tools["submit"]({"plan_json": "{}"})

    runner, _ = runtime(tmp_path, execute, status_wait_seconds=600)
    with pytest.raises(TimeoutError, match="deadline"):
        runner.run_turn("Decide", SimpleNamespace(call=call), {})
    assert calls == ["status"]

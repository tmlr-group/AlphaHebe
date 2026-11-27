"""Constructed service-boundary checks, including opt-in real Docker execution."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.integrations._service_source_demo.service_source import (
    _SERVICES,
    HostService,
    ServiceSourceRunner,
)


class Continuations:
    identity = {"fixture": "untrusted-continuations"}

    def __init__(self, values):
        self.values = iter(values)
        self.inputs = []

    def run(self, files, **kwargs):
        self.inputs.append(kwargs["public_input"])
        return SimpleNamespace(value=next(self.values), candidate_error=None)


def run(runner):
    return runner.run({"main.py": ""}, entrypoint="main.py", function="run", public_input=7)


@pytest.mark.parametrize("as_module", [False, True])
def test_example_cli_resolves_local_helpers(tmp_path, as_module):
    root = Path(__file__).resolve().parents[4]
    if as_module:
        arguments = ["-m", "examples.integrations.service_source_smoke"]
        cwd = root
    else:
        arguments = [str(root / "examples/integrations/service_source_smoke.py")]
        cwd = tmp_path
    result = subprocess.run(
        [sys.executable, *arguments, "--help"],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "--image" in result.stdout and "--namespace-runtime" in result.stdout


def test_replay_distinguishes_json_boolean_from_integer():
    # Execute only the trusted embedded helper, never generated candidate code.
    namespace = {}
    exec(_SERVICES, namespace)
    namespace["history"] = [{"request": {"service": "model", "payload": 1}, "response": 2}]
    with pytest.raises(RuntimeError, match="diverged"):
        namespace["call"]("model", True)
    assert namespace["call"]("model", 1) == 2


def test_host_retains_actual_calls_and_does_not_repeat_them():
    calls = []

    def invoke(payload, *, timeout_s):
        calls.append((payload, timeout_s))
        return {"text": "answer"}

    backend = Continuations(
        [
            {"kind": "call", "request": {"service": "model", "payload": {"query": "public"}}},
            {"kind": "result", "value": 42},
        ]
    )
    runner = ServiceSourceRunner(backend, {"model": HostService({"model": "fixture"}, invoke)})
    result = run(runner)
    assert calls == [({"query": "public"}, 120.0)]
    assert result.value == 42
    assert result.service_trace[0]["response"] == {"text": "answer"}
    assert backend.inputs[0]["history"] == []
    assert backend.inputs[1]["history"] == list(result.service_trace)


@pytest.mark.parametrize(
    "service_request",
    [
        {"service": "secrets", "payload": {}},
        {"service": [], "payload": {}},
        {"service": "model", "payload": {}, "url": "https://unauthorized"},
    ],
)
def test_unauthorized_requests_never_invoke_host(service_request):
    def never(*args, **kwargs):
        pytest.fail("Untrusted request reached host")

    backend = Continuations([{"kind": "call", "request": service_request}])
    with pytest.raises(ValueError, match="unauthorized"):
        run(ServiceSourceRunner(backend, {"model": HostService({"fixture": True}, never)}))


def test_budget_exhaustion_does_not_call_host_again():
    calls = []
    service = HostService({"fixture": True}, lambda p, **kw: calls.append(p))
    request = {"kind": "call", "request": {"service": "model", "payload": 1}}
    with pytest.raises(RuntimeError, match="budget"):
        run(ServiceSourceRunner(Continuations([request, request]), {"model": service}, max_calls=1))
    assert calls == [1]


def test_service_failure_is_recorded_and_not_returned_as_success():
    events = []

    def fail(payload, **kwargs):
        raise TimeoutError("transport failed")

    backend = Continuations([{"kind": "call", "request": {"service": "model", "payload": 1}}])
    runner = ServiceSourceRunner(
        backend, {"model": HostService({"fixture": True}, fail)}, on_event=events.append
    )
    with pytest.raises(TimeoutError):
        run(runner)
    assert [e["kind"] for e in events] == [
        "target_container_completed",
        "service_started",
        "service_failed",
    ]
    assert events[-1]["error_type"] == "TimeoutError"


def test_oversized_request_is_rejected_before_host_call():
    def never(*args, **kwargs):
        pytest.fail("Oversized request reached host")

    backend = Continuations(
        [{"kind": "call", "request": {"service": "model", "payload": "x" * 1000}}]
    )
    with pytest.raises(ValueError, match="size"):
        run(
            ServiceSourceRunner(
                backend, {"model": HostService({"fixture": True}, never)}, max_payload_bytes=100
            )
        )


def test_actual_container_replays_two_services_and_propagates_changes():
    image = os.environ.get("ALPHAHEBE_SOURCE_TEST_IMAGE")
    if not image:
        pytest.skip("Requires explicit immutable Docker image")
    from alphahebe.integrations.diana.harnesses.container_source import DockerSourceRunner
    from alphahebe.integrations.diana.runtime.container_program import (
        ContainerProgramConfig,
        DockerPythonRunner,
    )

    calls = []

    def invoke(payload, *, timeout_s):
        calls.append(payload)
        return payload + 1

    runner = ServiceSourceRunner(
        DockerSourceRunner(DockerPythonRunner(ContainerProgramConfig(image, timeout_seconds=10))),
        {"model": HostService({"fixture": "increment"}, invoke)},
    )
    files = {
        "main.py": (
            "from hebe_services import call\n"
            "def run(x):\n"
            "    intent = call('model', x)\n"
            "    return call('model', intent * 2)\n"
        )
    }
    result = runner.run(files, entrypoint="main.py", function="run", public_input=3)
    assert result.value == 9 and calls == [3, 8]
    assert len({row.container_id for row in result.executions}) == 3
    files["main.py"] = files["main.py"].replace("intent * 2", "intent * 3")
    changed = runner.run(files, entrypoint="main.py", function="run", public_input=3)
    assert changed.value == 13 and calls == [3, 8, 3, 12]

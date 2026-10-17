"""Bounded host services for network-disabled Python target containers.

A deterministic continuation reruns the candidate with its own recorded service
responses. Credentials and provider configuration stay in trusted host callbacks.
Callbacks must validate requests and enforce their supplied transport timeout.
No scorer data is passed to this runner. Candidate results remain untrusted.
"""

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

from alphahebe._internal.json_file import canonical, digest

_SERVICES = """
import json
history = []
position = 0

class Pending(BaseException):
    def __init__(self, request):
        self.request = request

def call(name, payload):
    global position
    request = json.loads(json.dumps({'service': name, 'payload': payload}, allow_nan=False))
    if position == len(history):
        raise Pending(request)
    row = history[position]
    if json.dumps(request, sort_keys=True, allow_nan=False) != json.dumps(
        row['request'], sort_keys=True, allow_nan=False
    ):
        raise RuntimeError('Service replay diverged; target must be deterministic')
    position += 1
    return json.loads(json.dumps(row['response'], allow_nan=False))
"""

_ENTRY = """
import importlib.util
import sys
import hebe_services

def run(envelope):
    hebe_services.history = envelope['history']
    try:
        spec = importlib.util.spec_from_file_location('service_target', envelope['entrypoint'])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        value = getattr(module, envelope['function'])(envelope['input'])
        if hebe_services.position != len(hebe_services.history):
            raise RuntimeError('Target did not consume its recorded service history')
        return {'kind': 'result', 'value': value}
    except hebe_services.Pending as pending:
        return {'kind': 'call', 'request': pending.request}
"""


@dataclass(frozen=True)
class HostService:
    """Authorized callback: validate payload, enforce timeout, return JSON data.

    Identity must bind the provider/model, settings and request contract. The
    callback never receives scoring targets. Its identity is not a credential.
    """

    identity: dict
    invoke: Callable

    def __post_init__(self):
        if not isinstance(self.identity, dict) or not self.identity or not callable(self.invoke):
            raise ValueError("Service requires a nonempty identity and callable")
        canonical(self.identity)
        object.__setattr__(self, "identity", copy.deepcopy(self.identity))


@dataclass(frozen=True)
class ServiceSourceResult:
    value: object
    service_trace: tuple[dict, ...]
    executions: tuple


class ServiceSourceRunner:
    """Compose a DockerSourceRunner with named, caller-authorized host services.

    Targets must be deterministic between service calls; host model calls occur
    once, while pure candidate computation is replayed in fresh containers.
    There is no persistent filesystem, arbitrary networking or host code import.
    """

    def __init__(
        self,
        runner,
        services,
        *,
        max_calls=8,
        service_timeout_s=120.0,
        max_payload_bytes=262144,
        on_event=None,
    ):
        if (
            not isinstance(services, dict)
            or not services
            or any(
                not isinstance(name, str) or not name or not isinstance(service, HostService)
                for name, service in services.items()
            )
        ):
            raise ValueError("Declare named HostService bindings")
        if type(max_calls) is not int or max_calls < 1:
            raise ValueError("max_calls must be a positive integer")
        if type(max_payload_bytes) is not int or max_payload_bytes < 1:
            raise ValueError("max_payload_bytes must be a positive integer")
        if (
            isinstance(service_timeout_s, bool)
            or not isinstance(service_timeout_s, (float, int))
            or not math.isfinite(service_timeout_s)
            or service_timeout_s <= 0
        ):
            raise ValueError("service_timeout_s must be finite and positive")
        self.runner = runner
        self.services = dict(services)
        self.max_calls = max_calls
        self.service_timeout_s = service_timeout_s
        self.max_payload_bytes = max_payload_bytes
        if on_event is not None and not callable(on_event):
            raise ValueError("on_event must be callable")
        self.on_event = on_event

    @property
    def identity(self):
        return {
            "schema": "alphahebe.service-source.v1",
            "runtime": self.runner.identity,
            "services": {name: service.identity for name, service in self.services.items()},
            "max_calls": self.max_calls,
            "service_timeout_s": self.service_timeout_s,
            "max_payload_bytes": self.max_payload_bytes,
            "bootstrap_sha256": digest([_SERVICES, _ENTRY]),
        }

    def _bounded(self, value):
        if len(canonical(value)) > self.max_payload_bytes:
            raise ValueError("Service request/response exceeds authorized size")
        return copy.deepcopy(value)

    def _emit(self, event):
        if self.on_event is not None:
            self.on_event(copy.deepcopy(event))

    def run(self, files, *, entrypoint, function, public_input, owner=None):
        if not isinstance(files, dict) or entrypoint not in files:
            raise ValueError("Declare a source mapping and existing entrypoint")
        reserved = {"hebe_services.py", "_hebe_service_entry.py"}
        if reserved & set(files):
            raise ValueError("Candidate conflicts with reserved service runtime files")
        if not isinstance(function, str) or not function.isidentifier():
            raise ValueError("Declare a function identifier")
        source = {**files, "hebe_services.py": _SERVICES, "_hebe_service_entry.py": _ENTRY}
        history, executions = [], []
        # No cross-case cache: a record contains only this execution's responses.
        for _ in range(self.max_calls + 1):
            result = self.runner.run(
                source,
                entrypoint="_hebe_service_entry.py",
                function="run",
                public_input={
                    "entrypoint": "/tmp/harness/" + entrypoint,
                    "function": function,
                    "input": public_input,
                    "history": copy.deepcopy(history),
                },
                owner=owner,
            )
            executions.append(result)
            self._emit(
                {
                    "kind": "target_container_completed",
                    "index": len(executions) - 1,
                    "candidate_error": result.candidate_error,
                }
            )
            if result.candidate_error:
                raise RuntimeError(f"Target execution failed: {result.candidate_error}")
            envelope = result.value
            if not isinstance(envelope, dict):
                raise ValueError("Malformed service continuation")
            if envelope.get("kind") == "result" and set(envelope) == {"kind", "value"}:
                return ServiceSourceResult(envelope["value"], tuple(history), tuple(executions))
            if envelope.get("kind") != "call" or set(envelope) != {"kind", "request"}:
                raise ValueError("Malformed service continuation")
            request = self._bounded(envelope["request"])
            if (
                not isinstance(request, dict)
                or set(request) != {"service", "payload"}
                or not isinstance(request["service"], str)
                or request["service"] not in self.services
            ):
                raise ValueError("Target requested an unauthorized service")
            if len(history) >= self.max_calls:
                raise RuntimeError("Target service-call budget exhausted")
            # The callback is a trusted integration boundary, never candidate code.
            self._emit({"kind": "service_started", "index": len(history), "request": request})
            try:
                response = self.services[request["service"]].invoke(
                    copy.deepcopy(request["payload"]), timeout_s=self.service_timeout_s
                )
                response = self._bounded(response)
            except BaseException as exc:
                self._emit(
                    {
                        "kind": "service_failed",
                        "index": len(history),
                        "error_type": type(exc).__name__,
                    }
                )
                raise
            history.append({"request": request, "response": response})
            self._emit(
                {"kind": "service_completed", "index": len(history) - 1, "response": response}
            )
        raise AssertionError("Unreachable service continuation state")

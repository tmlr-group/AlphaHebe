"""Explicit endpoint/network policy is preserved across Podman server versions."""

import json
import sys
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.runtime import native
from tests.fixtures.legacy_examples.workflows._improver_demo.pi_podman import (
    PiPodmanRuntime,
    container_loopback_url,
)


@pytest.fixture
def transport(monkeypatch):
    calls = []

    class Runtime:
        selected = "pasta"
        rootless_value = True
        start_error = None

        def rootless(self):
            calls.append(("rootless",))
            return self.rootless_value

        def host_loopback_network(self):
            calls.append(("network",))
            if isinstance(self.selected, Exception):
                raise self.selected
            return self.selected

        def create(self, image, **kwargs):
            calls.append(("create", image, kwargs))

        def start_attached(self, name, **kwargs):
            calls.append(("start", name, kwargs))
            if self.start_error is not None:
                raise self.start_error
            return SimpleNamespace(stdout='{"answer":"retained actual observation"}')

    runtime = Runtime()
    monkeypatch.setitem(
        sys.modules,
        "alphacore.execution.container_runtime.podman_cli",
        SimpleNamespace(PodmanCLI=lambda: runtime),
    )
    monkeypatch.setattr(
        native,
        "native_harness",
        lambda: SimpleNamespace(
            validate_config=lambda config: calls.append(("validate", dict(config))),
            tree_digest=lambda path: "a" * 64,
            remove_container=lambda owner, name: calls.append(("remove", owner, name)),
        ),
    )
    return runtime, calls


def subject(**kwargs):
    return PiPodmanRuntime(
        "sha256:" + "a" * 64,
        api_base="http://host.containers.internal:1234/v1",
        tool_base_url="http://host.containers.internal:1235",
        session_token="fixture-session",
        **kwargs,
    )


@pytest.mark.parametrize("network", ["pasta", "slirp4netns:allow_host_loopback=true"])
def test_omitted_network_is_selected_only_at_execution(transport, network):
    runtime, calls = transport
    runtime.selected = network
    session = subject()
    assert [row[0] for row in calls] == ["validate"]
    result = session.run_turn("read evidence", None, {})
    assert result.final_text == "retained actual observation"
    assert [row[0] for row in calls].count("network") == 1
    created = next(row for row in calls if row[0] == "create")
    assert created[2]["network"] == network
    assert created[2]["remove"] is False
    assert "--read-only" in created[2]["extra_args"]
    assert "--cap-drop=ALL" in created[2]["extra_args"]
    started = next(row for row in calls if row[0] == "start")
    request = json.loads(started[2]["input_text"])
    assert request["config"]["api_base"] == "http://host.containers.internal:1234/v1"
    assert calls[-1] == ("remove", runtime, created[2]["name"])


@pytest.mark.parametrize("network", ["host", "pasta", "bridge", "slirp4netns:mtu=1500"])
def test_explicit_network_and_endpoints_are_not_changed(transport, network):
    runtime, calls = transport
    runtime.selected = AssertionError("must not probe an explicit network")
    session = subject(network=network)
    original_config = dict(session._request_config)
    original_extension = session._extension_source()
    session.run_turn("read evidence", None, {})
    assert not any(row[0] == "network" for row in calls)
    assert next(row for row in calls if row[0] == "create")[2]["network"] == network
    assert session._request_config == original_config
    assert session._extension_source() == original_extension


def test_unknown_server_selection_refuses_before_container_creation(transport):
    runtime, calls = transport
    runtime.selected = ValueError("unsupported server version")
    with pytest.raises(ValueError, match="unsupported server"):
        subject().run_turn("read evidence", None, {})
    assert not any(row[0] in {"create", "start", "remove"} for row in calls)


def test_nonrootless_refuses_before_network_selection(transport):
    runtime, calls = transport
    runtime.rootless_value = False
    with pytest.raises(RuntimeError, match="rootless"):
        subject().run_turn("read evidence", None, {})
    assert not any(row[0] in {"network", "create", "start", "remove"} for row in calls)


def test_provider_failure_still_cleans_exact_owned_container(transport):
    runtime, calls = transport
    runtime.start_error = RuntimeError("original transport error")
    with pytest.raises(RuntimeError, match="original transport error"):
        subject().run_turn("read evidence", None, {})
    created = next(row for row in calls if row[0] == "create")
    assert calls[-1] == ("remove", runtime, created[2]["name"])


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
@pytest.mark.parametrize(
    ("network", "gateway"),
    [
        ("slirp4netns:allow_host_loopback=true", "10.0.2.2"),
        ("pasta", "host.containers.internal"),
    ],
)
def test_only_declared_loopback_endpoint_is_mapped(host, network, gateway):
    assert (
        container_loopback_url(f"http://{host}:9876/v1?key=value#part", network=network)
        == f"http://{gateway}:9876/v1?key=value#part"
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.org:9876/v1",
        "http://127.0.0.1.evil:9876/v1",
        "http://127.0.0.1:9876@elsewhere/v1",
        "http://user:password@127.0.0.1:9876/v1",
        "https://127.0.0.1:9876/v1",
    ],
)
def test_nonlocal_or_credentialed_urls_are_not_rewritten(url):
    assert container_loopback_url(url, network="pasta") == url


@pytest.mark.parametrize("network", ["host", "bridge", "slirp4netns:mtu=1500"])
def test_other_explicit_networks_keep_declared_url(network):
    url = "http://127.0.0.1:9876/v1"
    assert container_loopback_url(url, network=network) == url


def test_historical_url_helper_default_keeps_slirp_gateway():
    assert container_loopback_url("http://127.0.0.1:9876/v1") == "http://10.0.2.2:9876/v1"

"""Pi 1.5.0 proposal guidance and known-invalid API rejection."""

from types import SimpleNamespace

import pytest

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.diana._internal.harness_hooks import invalid_pi_extension_api
from alphahebe.integrations.diana.harnesses.harness_source import (
    HarnessSourceDianaExecutor,
    _mock_provider_host,
)


@pytest.mark.parametrize(
    "name",
    [
        "appendSystemPrompt",
        "addSystemMessage",
        "injectSystemMessage",
        "addMessage",
        "setSystemPrompt",
        "system",
    ],
)
def test_known_invalid_pi_api_is_rejected_before_runtime(name):
    source = f"export default (pi) => pi.{name}('guidance');"
    reason = invalid_pi_extension_api(source)
    assert f"Pi 1.5.0 has no pi.{name} API" in reason
    assert "before_agent_start" in reason
    assert "No ALE trial was run" in reason


def test_supported_before_agent_start_api_is_not_rejected():
    source = """
export default (pi) => pi.on("before_agent_start", async (event) => ({
  systemPrompt: event.systemPrompt + "\\n\\nUse public checks.",
}));
"""
    assert invalid_pi_extension_api(source) is None


def test_executor_returns_corrective_reason_without_starting_runtime():
    executor = object.__new__(HarnessSourceDianaExecutor)
    executor.prompt_mutation = None
    executor.bundle_scope = False
    executor.agent = {"name": "pi"}
    executor.entrypoint = "candidate.ts"
    candidate = SourceTree(
        "a" * 40,
        {"candidate.ts": b"export default (pi) => pi.setSystemPrompt('lost');"},
    )
    reason = executor.candidate_effect(SimpleNamespace(), candidate)
    assert "no pi.setSystemPrompt API" in reason
    assert "No ALE trial was run" in reason


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        ({"runtime": "process"}, "127.0.0.1"),
        ({"runtime": "podman", "network_isolation": True}, "127.0.0.1"),
        ({"runtime": "podman", "network_isolation": False}, "10.0.2.2"),
        ({"runtime": "podman"}, "10.0.2.2"),
    ],
)
def test_mock_provider_host_matches_model_connection_namespace(settings, expected):
    assert _mock_provider_host(settings) == expected

"""Native training refuses incompatible providers before allocating workers."""

from importlib.util import find_spec

import pytest

from alphahebe.integrations.apollo import runtime, training
from alphahebe.integrations.verl import provenance


def test_native_training_api_version_is_explicit():
    assert training.NATIVE_TRAINING_API_VERSION == 1


@pytest.mark.skipif(
    find_spec("alphaapollo") is None, reason="Actual runtime facade requires alphaapollo"
)
def test_runtime_facade_preserves_actual_apollo_object_identity():
    import alphaapollo.native_runtime as provider

    assert runtime.require_runtime() is provider
    assert runtime.AgentTask is provider.AgentTask
    assert runtime.AlphaApolloAgentRuntime is provider.AlphaApolloAgentRuntime
    assert runtime.ArtifactStore is provider.ArtifactStore


@pytest.mark.skipif(
    find_spec("alphaapollo") is None, reason="Actual runtime facade requires alphaapollo"
)
@pytest.mark.parametrize("version", [None, True, 2])
def test_wrong_native_runtime_api_is_rejected(monkeypatch, version):
    import alphaapollo.native_runtime as provider

    monkeypatch.setattr(provider, "NATIVE_RUNTIME_API_VERSION", version)
    with pytest.raises(RuntimeError, match="API version 1"):
        runtime.require_runtime()


def test_training_pin_failure_precedes_runtime_or_worker_allocation(monkeypatch):
    def wrong_pin():
        raise RuntimeError("Untrusted training source")

    monkeypatch.setattr(provenance, "verify_runtime", wrong_pin)
    monkeypatch.setattr(runtime, "require_runtime", lambda: pytest.fail("Must validate pin first"))
    with pytest.raises(RuntimeError, match="Untrusted training source"):
        training.run_native_training({})

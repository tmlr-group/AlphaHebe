"""Owned-policy transport checks; fixtures do not attest a real loaded model."""

import copy
import json
from dataclasses import asdict
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.serving.policy_server import PolicyServer
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@pytest.fixture
def plan():
    return SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 8, 1.0, 1
    )


def request(plan):
    return {
        "model": "owned-model",
        "messages": [{"role": "user", "content": "public"}],
        "max_tokens": plan.max_new_tokens,
        "temperature": plan.temperature,
        "stream": False,
        "n": 1,
        "return_token_ids": True,
    }


def completion():
    return {
        "model": "owned-model",
        "prompt_token_ids": [1, 2],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop",
                "token_ids": [3, 4],
                "native_log_probs": [-0.2, -0.3],
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }


def make_server(plan, complete):
    return PolicyServer(
        SimpleNamespace(model_name="owned-model"), plan, "step-1-sync-1", 2, complete=complete
    )


def test_transport_preserves_native_ids_and_attests_owned_publication(plan):
    calls = []
    native = completion()

    def complete(payload):
        calls.append(payload)
        return native

    with make_server(plan, complete) as server:
        body = json.dumps(request(plan)).encode()
        with pytest.raises(HTTPError) as rejected:
            urlopen(Request(server.url + "/v1/chat/completions", data=body), timeout=3)
        assert rejected.value.code == 403
        assert not calls
        response = json.loads(
            urlopen(
                Request(
                    server.url + "/v1/chat/completions",
                    data=body,
                    headers={"Authorization": "Bearer " + server.key},
                ),
                timeout=3,
            ).read()
        )
        assert response["prompt_token_ids"] == [1, 2]
        assert response["choices"] == native["choices"]
        assert response["policy"] == asdict(plan.policy)
        assert response["policy_publication"] == "step-1-sync-1"
        assert response["model_identity"] == server.model_identity
        assert calls == [request(plan)]
        assert "policy" not in native
    server.close()
    assert not server.thread.is_alive()


@pytest.mark.parametrize(
    "changed",
    [
        {"model": "foreign"},
        {"policy_publication": "old-version"},
        {"policy": {"weights_digest": "d" * 64}},
        {"policy_identity": {"weights_digest": "d" * 64}},
        {"model_identity": {"model_name": "foreign"}},
    ],
)
def test_existing_backend_identity_cannot_be_overwritten(plan, changed):
    server = make_server(plan, lambda _: {**completion(), **changed})
    try:
        with pytest.raises(ValueError, match="different|differs"):
            server._complete(request(plan))
    finally:
        server.close()


@pytest.mark.parametrize(
    "changed", [{"model": "foreign"}, {"max_tokens": 9}, {"temperature": 0.7}, {"n": 2}]
)
def test_request_must_match_bound_plan_before_generation(plan, changed):
    calls = []
    server = make_server(plan, lambda value: calls.append(value))
    try:
        with pytest.raises(ValueError, match="authorized sampling plan"):
            server._complete({**request(plan), **changed})
        assert not calls
    finally:
        server.close()


def test_external_url_is_not_a_checkpoint_attestation(plan):
    backend = SimpleNamespace(model_name="owned-model", url="http://external", key="secret")
    with pytest.raises(TypeError, match="owned, started checkpoint"):
        PolicyServer(backend, plan, "publication", 2)


def test_callback_cannot_mutate_the_capture_request(plan):
    original = request(plan)
    retained = copy.deepcopy(original)

    def complete(payload):
        payload["messages"][0]["content"] = "changed"
        return completion()

    server = make_server(plan, complete)
    try:
        server._complete(original)
        assert original == retained
    finally:
        server.close()


def test_provider_failure_is_not_disclosed_to_agent(plan):
    def complete(_payload):
        raise RuntimeError("private-provider-secret")

    with make_server(plan, complete) as server:
        with pytest.raises(HTTPError) as rejected:
            urlopen(
                Request(
                    server.url + "/v1/chat/completions",
                    data=json.dumps(request(plan)).encode(),
                    headers={"Authorization": "Bearer " + server.key},
                ),
                timeout=3,
            )
        assert rejected.value.code == 502
        assert b"private-provider-secret" not in rejected.value.read()

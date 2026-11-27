"""Pi binding/lifecycle fixtures; real Podman and model smokes run separately."""

import copy
import json
import sys
from dataclasses import asdict
from types import SimpleNamespace

import pytest

pytest.importorskip("alphadiana")

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana._internal import native_training
from alphahebe.integrations.diana._internal.native_config import checkpoint_settings
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


@pytest.fixture
def plan():
    return SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 8, 1.0, 1
    )


@pytest.fixture
def settings():
    return checkpoint_settings(
        {
            "image": "sha256:" + "d" * 64,
            "inference_python": sys.executable,
            "context_window": 1024,
        }
    )


def task():
    return SimpleNamespace(
        ground_truth=None,
        task_id="task",
        problem="public problem",
        metadata={"sample_index": 0},
        attachments={"public.txt": b"public attachment"},
    )


@pytest.mark.parametrize(
    "field", ["api_base", "api_key", "model", "training", "policy", "_execution_id"]
)
def test_harness_config_cannot_override_owned_binding(field):
    with pytest.raises(ValueError, match="settings"):
        checkpoint_settings(
            {"image": "sha256:" + "d" * 64, "inference_python": sys.executable, field: "x"}
        )


@pytest.mark.parametrize("value", ["mutable-tag:latest", "sha256:bad", None])
def test_image_must_be_immutable(value):
    with pytest.raises(ValueError, match="immutable"):
        checkpoint_settings({"image": value, "inference_python": sys.executable})


@pytest.mark.parametrize("value", [True, False])
def test_finalization_is_explicit_and_defaults_off(value):
    config = {"image": "sha256:" + "d" * 64, "inference_python": sys.executable}
    assert checkpoint_settings(config)["finalize_at_budget"] is False
    assert (
        checkpoint_settings({**config, "finalize_at_budget": value})["finalize_at_budget"] is value
    )


@pytest.mark.parametrize("value", [1, "true", None])
def test_invalid_finalization_rejected_before_execution(value):
    with pytest.raises(ValueError, match="finalize_at_budget"):
        checkpoint_settings(
            {
                "image": "sha256:" + "d" * 64,
                "inference_python": sys.executable,
                "finalize_at_budget": value,
            }
        )


@pytest.mark.parametrize("value", [None, True, "text", []])
def test_invalid_logprob_format_rejected_before_execution(value):
    with pytest.raises(ValueError, match="logprob_format"):
        checkpoint_settings(
            {
                "image": "sha256:" + "d" * 64,
                "inference_python": sys.executable,
                "logprob_format": value,
            }
        )


@pytest.mark.parametrize("value", [0, True, 16_385])
def test_context_window_must_fit_native_server(value):
    with pytest.raises(ValueError, match="context_window"):
        checkpoint_settings(
            {
                "image": "sha256:" + "d" * 64,
                "inference_python": sys.executable,
                "context_window": value,
            }
        )


def test_public_boundary_and_dispatch_checked_before_services(plan, settings):
    private = task()
    private.ground_truth = "private"
    with pytest.raises(PermissionError, match="public task"):
        native_training.run_episode(
            private, plan, settings, None, native_name="pi", execution_id="f" * 32
        )
    public = task()
    public.metadata["sample_index"] = True
    with pytest.raises(ValueError, match="authorized sampling plan"):
        native_training.run_episode(
            public, plan, settings, None, native_name="pi", execution_id="f" * 32
        )
    with pytest.raises(ValueError, match="exactly 32"):
        native_training.run_episode(
            task(), plan, settings, None, native_name="pi", execution_id="grpo-step-1"
        )


def test_incompatible_capture_api_refuses_before_agent_or_server(plan, settings, monkeypatch):
    from alphadiana.harness import capture

    monkeypatch.setattr(capture, "NATIVE_CAPTURE_API_VERSION", 2)

    def forbidden(*args, **kwargs):
        raise AssertionError("incompatible capture provider reached a native side effect")

    monkeypatch.setattr(native_training, "new_native_agent", forbidden)
    monkeypatch.setattr(native_training, "PolicyServer", forbidden)
    with pytest.raises(RuntimeError, match="API version 1"):
        native_training.run_episode(
            task(), plan, settings, None, native_name="pi", execution_id="f" * 32
        )


@pytest.mark.parametrize("native_name", ["pi", "deepseek_harness"])
@pytest.mark.parametrize("publication", [None, "step-1-sync-1"])
@pytest.mark.parametrize("finalize_at_budget", [False, True])
@pytest.mark.parametrize(
    "corrupt_field",
    [None, "task_id", "policy_attestation", "model_identity", "sampling_plan", "harness"],
)
def test_episode_delegates_to_pi_and_checks_native_result(
    plan, settings, publication, corrupt_field, monkeypatch, native_name, finalize_at_budget
):
    settings = {
        **settings,
        "finalize_at_budget": finalize_at_budget,
        "logprob_format": "token-id-content",
    }
    calls = []
    captured = {}
    expected_publication = publication or "checkpoint-" + plan.policy.weights_digest

    class Server:
        url = "http://127.0.0.1:9999"
        key = "ephemeral"
        model_identity = {
            "model_name": "owned-model",
            "model_revision": expected_publication,
            "tokenizer_digest": plan.policy.tokenizer_digest,
            "chat_template_digest": plan.policy.chat_template_digest,
        }

        def __init__(self, backend, bound_plan, bound_publication, timeout, *, complete):
            assert bound_plan == plan
            assert bound_publication == expected_publication

        def __enter__(self):
            calls.append("server-start")
            return self

        def __exit__(self, *args):
            calls.append("server-stop")

    class Pi:
        def setup(self, config):
            captured.update(copy.deepcopy(config))
            calls.append("pi-setup")

        def solve(self, public):
            assert public is dispatched
            calls.append("pi-solve")
            response = SimpleNamespace(
                metadata={
                    "hebe_training": {
                        "schema": "alphadiana.native-training.v1",
                        "harness": native_name,
                        "tokens_native": True,
                        "trajectory_complete": True,
                        "round_id": plan.round_id,
                        "task_id": public.task_id,
                        "sample_index": public.metadata["sample_index"],
                        "policy": asdict(plan.policy),
                        "sampling_plan": asdict(plan),
                        "model_identity": Server.model_identity,
                        "policy_publication": expected_publication,
                        "policy_attestation": "verified",
                        "attempt_id": "fixture-attempt",
                        "termination_reason": "eos",
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                        "turns": [
                            {
                                "prompt_token_ids": [1, 2],
                                "response_token_ids": [3],
                                "response_mask": [1],
                                "behavior_log_probs": [-0.3],
                            }
                        ],
                    }
                }
            )
            if corrupt_field is not None:
                response.metadata["hebe_training"][corrupt_field] = "foreign"
            return response

        def teardown(self):
            calls.append("pi-stop")

    monkeypatch.setattr(native_training, "PolicyServer", Server)

    def factory(name):
        assert name == native_name
        return Pi()

    monkeypatch.setattr(native_training, "new_native_agent", factory)
    dispatched = task()

    def execute():
        return native_training.run_episode(
            dispatched,
            plan,
            settings,
            SimpleNamespace(model_name="owned-model"),
            native_name=native_name,
            execution_id="f" * 32,
            publication=publication,
        )

    if corrupt_field is not None:
        with pytest.raises(ValueError, match="bound policy or sampling plan"):
            execute()
    else:
        result = execute()
        assert result.metadata["hebe_training"]["sampling_plan"] == asdict(plan)
    assert captured["training"]["algorithm"] == ("grpo" if publication else "sft")
    assert captured["training"]["require_logprobs"] is (publication is not None)
    assert captured["training"]["require_policy_attestation"] is True
    assert captured["training"]["require_model_attestation"] is True
    assert captured["training"]["logprob_format"] == "token-id-content"
    assert captured["context_window"] == settings["context_window"]
    assert captured["training"]["finalize_at_budget"] is finalize_at_budget
    assert captured["_execution_id"] == "f" * 32
    assert calls == ["server-start", "pi-setup", "pi-solve", "pi-stop", "server-stop"]


def test_pi_setup_failure_still_tears_down(plan, settings, monkeypatch):
    calls = []

    class Server:
        url, key, model_identity = "http://127.0.0.1:1", "ephemeral", {}

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append("server-stop")

    class Pi:
        def setup(self, config):
            raise RuntimeError("setup failed")

        def teardown(self):
            calls.append("pi-stop")

    monkeypatch.setattr(native_training, "PolicyServer", Server)
    monkeypatch.setattr(native_training, "new_native_agent", lambda name: Pi())
    with pytest.raises(RuntimeError, match="setup failed"):
        native_training.run_episode(
            task(),
            plan,
            settings,
            SimpleNamespace(model_name="m"),
            native_name="pi",
            execution_id="f" * 32,
        )
    assert calls == ["pi-stop", "server-stop"]


def test_execution_lease_is_created_once_and_rejects_malformed_cleanup(tmp_path):
    native_training.record_execution(tmp_path, "f" * 32)
    assert json.loads((tmp_path / "native-execution.json").read_text()) == {
        "execution_id": "f" * 32
    }
    with pytest.raises(FileExistsError):
        native_training.record_execution(tmp_path, "e" * 32)
    with pytest.raises(ValueError, match="exactly 32"):
        native_training.record_execution(tmp_path, "bad")
    (tmp_path / "native-execution.json").write_text(json.dumps({"execution_id": "bad"}))
    with pytest.raises(ValueError, match="cleanup lease"):
        native_training.cleanup_execution(tmp_path)


def test_cleanup_uses_only_durable_execution_label(tmp_path, monkeypatch):
    native = pytest.importorskip("alphadiana.harness.native")
    calls = []
    monkeypatch.setattr(native, "cleanup_podman_execution", calls.append)
    native_training.cleanup_execution(tmp_path)
    assert not calls
    native_training.record_execution(tmp_path, "f" * 32)
    native_training.cleanup_execution(tmp_path)
    assert calls == ["f" * 32]


def test_native_diana_two_turn_capture_projects_to_hebe_batch(plan):
    """Use upstream capture validation, not a second Hebe capture implementation."""
    records_api = pytest.importorskip("alphadiana.harness.capture.records")
    producer_api = pytest.importorskip("alphadiana.harness.capture.producer")
    from alphahebe.integrations.diana.training.batch_sampling import project_training_batch

    identity = {
        "model_name": "owned-model",
        "model_revision": "step-1-sync-1",
        "tokenizer_digest": plan.policy.tokenizer_digest,
        "chat_template_digest": plan.policy.chat_template_digest,
    }
    native_plan = records_api.SamplingPlan.from_dict(
        {
            **asdict(plan),
            "algorithm": "grpo",
            "model_identity": identity,
            "policy_publication": "step-1-sync-1",
        }
    )
    records = []
    tool = {"id": "tool-1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
    messages = [{"role": "user", "content": "public"}]
    for index in range(plan.group_size):
        capture = producer_api.NativeCapture(
            native_plan,
            "task",
            index,
            "owned-model",
            2,
            require_logprobs=True,
            require_policy_attestation=True,
        )
        for turn_index in range(2):
            request_messages = copy.deepcopy(messages)
            if turn_index:
                request_messages.extend(
                    [
                        {"role": "assistant", "content": None, "tool_calls": [tool]},
                        {"role": "tool", "tool_call_id": "tool-1", "content": "observation"},
                    ]
                )
            request = capture.prepare({"model": "owned-model", "messages": request_messages})
            prompt = [1, 2] if not turn_index else [1, 2, 3, 4, 99]
            capture.record(
                request,
                {
                    "model": "owned-model",
                    "model_identity": identity,
                    "policy": asdict(plan.policy),
                    "policy_publication": "step-1-sync-1",
                    "prompt_token_ids": prompt,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "answer"}
                            if turn_index
                            else {"role": "assistant", "content": None, "tool_calls": [tool]},
                            "finish_reason": "stop" if turn_index else "tool_calls",
                            "token_ids": [5, 6] if turn_index else [3, 4],
                            "native_log_probs": [-0.2, -0.3],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt),
                        "completion_tokens": 2,
                        "total_tokens": len(prompt) + 2,
                    },
                },
            )
        projected = capture.capture().to_dict()
        projected.pop("calls")
        records.append(
            {
                "task_id": "task",
                "sample_index": index,
                "score_status": "valid_scored",
                "finish_reason": "stop",
                "score": float(index),
                "correct": bool(index),
                "metadata": {"hebe_training": projected},
            }
        )
    batch = project_training_batch(
        plan,
        {
            "manifest": {
                "samples_independent": True,
                "num_samples": plan.group_size,
                "expected_task_ids": ["task"],
            },
            "records": records,
        },
        algorithm="grpo",
    )
    assert len(batch.samples) == 2
    for sample in batch.samples:
        assert len(sample.turns) == 2
        assert sample.turns[1].prompt_token_ids[-1] == 99
        assert all(99 not in turn.response_token_ids for turn in sample.turns)
        assert all(turn.response_mask == (1, 1) for turn in sample.turns)


@pytest.mark.parametrize("native_name", ["pi", "deepseek_harness"])
def test_real_native_episode_through_owned_policy_server(plan, native_name):
    """Real containers and HTTP policy transport; deterministic tokens, no training claim."""
    import os

    from alphadiana.benchmarks.base import BenchmarkTask

    image = os.environ.get("ALPHADIANA_NATIVE_IMAGE")
    if not image:
        pytest.skip("Set ALPHADIANA_NATIVE_IMAGE to the pinned native runtime image")
    calls = []

    def complete(request):
        calls.append(request)
        results = [m for m in request["messages"] if m["role"] == "tool"]
        if results:
            assert "HEBE_NATIVE_OK" in str(results[0]["content"])
            message = {"role": "assistant", "content": "answer"}
        else:
            tool = next(
                t["function"]
                for t in request["tools"]
                if t["function"]["name"] in {"bash", "persistent_bash"}
            )
            field = "command" if "command" in tool["parameters"]["properties"] else "script"
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "native-tool",
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "arguments": json.dumps({field: "printf HEBE_NATIVE_OK"}),
                        },
                    }
                ],
            }
        return {
            "id": "fixture",
            "object": "chat.completion",
            "created": 1,
            "model": "owned-model",
            "prompt_token_ids": [1, 2],
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": "stop" if results else "tool_calls",
                    "token_ids": [3, 4],
                    "native_log_probs": [-0.2, -0.3],
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        }

    response = native_training.run_episode(
        BenchmarkTask("task", "Run the shell then answer.", None, metadata={"sample_index": 0}),
        plan,
        checkpoint_settings(
            {
                "image": image,
                "inference_python": sys.executable,
                "timeout": 45,
                "max_model_calls": 2,
            }
        ),
        SimpleNamespace(model_name="owned-model"),
        native_name=native_name,
        execution_id="e" * 32,
        complete=complete,
        publication="step-1-sync-1",
    )
    assert response.answer == "answer" and len(calls) == 2
    capture = response.metadata["hebe_training"]
    assert capture["harness"] == native_name and capture["policy_attestation"] == "verified"
    assert len(capture["turns"]) == 2
    assert all(t["behavior_log_probs"] == (-0.2, -0.3) for t in capture["turns"])


@pytest.mark.parametrize("executable", ["pi_bin", "dsh_python"])
def test_process_checkpoint_binding_requires_supported_owned_host_runtime(tmp_path, executable):
    root = tmp_path / "processes"
    root.mkdir(mode=0o700)
    config = {
        "runtime": "process",
        executable: sys.executable,
        "process_root": str(root),
        "inference_python": sys.executable,
    }
    if sys.platform not in {"linux", "darwin"}:
        with pytest.raises(ValueError, match="requires Linux or a qualified native macOS host"):
            checkpoint_settings(config)
        return
    resolved = checkpoint_settings(config)
    assert resolved["runtime"] == "process"
    assert "image" not in resolved
    assert resolved[executable] == sys.executable


@pytest.mark.parametrize(
    "executables", [{}, {"pi_bin": sys.executable, "dsh_python": sys.executable}]
)
def test_process_checkpoint_binding_requires_one_executable(tmp_path, executables):
    root = tmp_path / "processes"
    root.mkdir(mode=0o700)
    with pytest.raises(ValueError, match="exactly one of pi_bin or dsh_python"):
        checkpoint_settings(
            {
                "runtime": "process",
                "process_root": str(root),
                "inference_python": sys.executable,
                **executables,
            }
        )


def test_process_cleanup_uses_the_persisted_execution_and_owned_root(tmp_path, monkeypatch):
    from alphadiana.harness._native import process as native_process

    calls = []
    monkeypatch.setattr(
        native_process, "cleanup_execution", lambda ident, root: calls.append((ident, root))
    )
    root = str(tmp_path / "processes")
    native_training.record_execution(
        tmp_path, "f" * 32, settings={"runtime": "process", "process_root": root}
    )
    native_training.cleanup_execution(tmp_path)
    assert calls == [("f" * 32, root)]

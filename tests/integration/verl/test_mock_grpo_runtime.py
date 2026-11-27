"""Mock GPU/RPC seams around the actual two-round GRPO composition.

Real code composes requests/configuration, dispatches and scores Diana samples,
builds token rows, computes native advantages, checks numeric evidence and
publishes safetensors manifests. A constructed CPU actor replaces GPU updates;
this validates usability and ownership, not real-model training or GPU parity.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.on_policy import grpo
from alphahebe.integrations.bindings.huggingface import capture_checkpoint
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TrainingBatch

torch = pytest.importorskip("torch")
pytest.importorskip("verl")
pytest.importorskip("alphadiana")

_MISSING = object()


def _checkpoint(directory):
    from safetensors.torch import save_file

    directory.mkdir()
    (directory / "config.json").write_text(
        json.dumps({"model_type": "fixture", "dtype": "float32"})
    )
    (directory / "tokenizer_config.json").write_text('{"chat_template":"mock-template"}')
    (directory / "tokenizer.json").write_text("{}")
    save_file(
        {"mock_actor.weight": torch.tensor([0.0], dtype=torch.float32)},
        directory / "model.safetensors",
    )
    return capture_checkpoint(directory)


@pytest.fixture
def mock_grpo_runtime(tmp_path, monkeypatch):
    """Temporary mocks have native signatures and never start a Ray/GPU service."""
    import ray
    from alphadiana.workflows.setup.components import AgentRegistry, register_builtin_components
    from safetensors.torch import save_file

    importlib.import_module("verl.trainer.main_ppo")
    from verl.trainer.main_ppo_v0 import BaseTaskRunner
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer, Role
    from verl.utils import tensordict_utils as tu
    from verl.workers.rollout.replica import TokenOutput

    package = importlib.import_module("alphahebe.backends.verl.on_policy")
    rollout_package = importlib.import_module("verl.workers.rollout")
    runner_name = "alphahebe.backends.verl.on_policy.grpo_runner"
    gpu_name = "verl.workers.rollout.vllm_rollout"
    old_runner = sys.modules.get(runner_name, _MISSING)
    old_runner_attribute = getattr(package, "grpo_runner", _MISSING)
    old_gpu = sys.modules.get(gpu_name, _MISSING)
    old_server = sys.modules.get(gpu_name + ".vllm_async_server", _MISSING)
    old_gpu_attribute = getattr(rollout_package, "vllm_rollout", _MISSING)
    assert Path(grpo.__file__).resolve().is_relative_to(Path(__file__).parents[3])
    state = SimpleNamespace(
        initialized=False,
        fail=None,
        events=[],
        trainers=[],
        prompts=[],
        updates=[],
        dispatches=[],
        cancelled=[],
        value=torch.tensor([0.0], dtype=torch.float32, requires_grad=True),
    )
    baseline = _checkpoint(tmp_path / "baseline")
    plan = SamplingPlan("mock-round", baseline.policy, ("task",), 2, 4, 0.7, 17)
    request = {
        "checkpoint": asdict(baseline),
        "sampling_plan": asdict(plan),
        "training_envelope": {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "max_concurrent": 1,
                "benchmark_config": {
                    "problems": [
                        {
                            "id": "task",
                            "problem": "Public fixture question",
                            "answer": "PRIVATE_GOLD",
                        }
                    ]
                },
            }
        },
        "output_dir": str(tmp_path / "mock-native"),
        "total_steps": 2,
        "learning_rate": 0.01,
        "micro_batch_size": 2,
        "max_prompt_tokens": 8,
    }

    class Tokenizer:
        all_special_ids = [0, 9]
        special_tokens_map = {"eos_token": "<eos>", "pad_token": "<pad>"}
        chat_template = "mock-template"

        def get_vocab(self):
            return {"<pad>": 0, "wrong": 3, "correct": 4, "<eos>": 9}

        name_or_path = baseline.directory
        chat_template = "mock-template"
        pad_token_id = 0
        eos_token_id = 9

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert tokenize and add_generation_prompt
            assert messages[0]["role"] == "user"
            assert messages[0]["content"] in {"Public fixture question", "Other public question"}
            state.prompts.append(messages)
            return [1, 2]

        def decode(self, token_ids, *, skip_special_tokens=True):
            return "PRIVATE_GOLD" if token_ids[0] == 3 else "wrong"

    class TokenClient:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
            assert prompt_ids == [1, 2] and sampling_params["logprobs"] is True
            _, task_id, index = request_id.rsplit(":", 2)
            state.dispatches.append((request_id, task_id, sampling_params["seed"]))
            return TokenOutput(
                token_ids=[3 if index == "0" and task_id != "easy" else 4, 9],
                log_probs=[-0.25, -0.5],
                stop_reason="completed",
            )

    class NativeServer:
        async def launch_server(self, master_address=None, master_port=None, dp_rpc_port=None):
            raise AssertionError("the mock must never launch a vLLM server")

    class NativeReplica:
        def __init__(
            self,
            replica_rank,
            config,
            model_config,
            gpus_per_node=8,
            is_reward_model=False,
            is_teacher_model=False,
            name_suffix="",
        ):
            self.replica_rank = replica_rank

    def reply(call):
        try:
            result = call()
            if inspect.isawaitable(result):
                result = asyncio.run(result)
            return SimpleNamespace(value=result, error=None)
        except Exception as error:
            return SimpleNamespace(value=None, error=error)

    def get(reference, *, timeout=None):
        if isinstance(reference, list):
            return [get(item) for item in reference]
        if reference.error is not None:
            raise reference.error
        return reference.value

    def initialize(
        *,
        address,
        num_cpus,
        num_gpus,
        include_dashboard,
        object_store_memory,
        _temp_dir,
        runtime_env,
    ):
        assert address == "local" and num_gpus == 1 and not include_dashboard
        assert Path(_temp_dir).is_dir() and object_store_memory > 0 and num_cpus >= 1
        state.environment = runtime_env["env_vars"]
        state.events.append("ray.init")
        if state.fail == "ray_initialize":
            raise RuntimeError("mock Ray initialization failed")
        state.initialized = True

    def shutdown():
        state.initialized = False
        state.events.append("ray.shutdown")

    def execute_actor(function, config):
        # A real actor has a private environment, including any changes made
        # by imports or its native worker; restore the whole mapping on return.
        with mock_patch.dict(os.environ, state.environment):
            return function(config)

    register_builtin_components()
    original_agents = AgentRegistry._registry
    original_agent_entries = dict(original_agents)
    gpu = ModuleType(gpu_name)
    gpu.__path__ = []
    server_module = ModuleType(gpu_name + ".vllm_async_server")
    server_module.vLLMHttpServer, server_module.vLLMReplica = NativeServer, NativeReplica
    gpu.vllm_async_server = server_module
    try:
        sys.modules.pop(runner_name, None)
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, gpu_name, gpu)
            patch.setitem(sys.modules, server_module.__name__, server_module)
            patch.setattr(rollout_package, "vllm_rollout", gpu, raising=False)
            patch.setattr(package, "grpo_runner", None, raising=False)
            runner = importlib.import_module(runner_name)
            assert Path(runner.__file__).resolve().is_relative_to(Path(__file__).parents[3])
            from alphahebe.integrations.diana.training.sampling import sample_with_diana

            def remote(*targets, **resources):
                if targets:
                    assert targets == (runner.HebeVLLMHttpServer,)
                    return SimpleNamespace(mock_server_class=targets[0])

                def decorate(target):
                    if target is runner.DianaTaskRunner:
                        assert resources == {"num_cpus": 1}

                        def create():
                            actor = target()
                            return SimpleNamespace(
                                run=SimpleNamespace(
                                    remote=lambda config: reply(
                                        lambda: execute_actor(actor.run, config)
                                    )
                                )
                            )

                        return SimpleNamespace(remote=create)
                    assert target is sample_with_diana
                    assert resources == {"num_cpus": 1, "max_calls": 1}

                    def sample(*args, **kwargs):
                        if state.fail == "sampling":
                            return SimpleNamespace(
                                value=None,
                                error=ray.exceptions.GetTimeoutError("mock sampling deadline"),
                            )
                        # A real worker has one-shot process lifetime; restore its
                        # temporary bound/public harness classes after this RPC.
                        with (
                            pytest.MonkeyPatch.context() as registries,
                            mock_patch.dict(os.environ),
                        ):
                            registries.setattr(
                                AgentRegistry, "_registry", dict(AgentRegistry._registry)
                            )

                            def execute_sampling():
                                result = target(*args, **kwargs)
                                if state.fail == "runtime_identity":
                                    result["runtime"] = {
                                        **result["runtime"],
                                        "code_digest": "0" * 64,
                                    }
                                return result

                            return reply(execute_sampling)

                    return SimpleNamespace(remote=sample)

                return decorate

            class ActorWorker:
                def compute_log_prob(self, data):
                    outputs = []
                    width = data["prompts"].shape[1]
                    for index, ids in enumerate(data["input_ids"].unbind()):
                        prompt = int(data["attention_mask"][index, :width].sum())
                        # An independent fixture oracle, not copied rollout
                        # values: token 3/4 has logp -0.25 and EOS 9 has -0.5.
                        assert ids.tolist() in ([1, 2, 3, 9], [1, 2, 4, 9])
                        values = torch.zeros(len(ids), dtype=torch.float32)
                        values[prompt - 1 : len(ids) - 1] = torch.tensor([-0.25, -0.5])
                        if state.fail == "likelihood":
                            values[prompt - 1 : len(ids) - 1] += 0.5
                        outputs.append(values)
                    logs = torch.nested.as_nested_tensor(outputs, layout=torch.jagged)
                    return tu.get_tensordict(
                        {"log_probs": logs, "entropy": torch.zeros_like(logs)},
                        non_tensor_dict={"metrics": {"mfu": 0.0}},
                    )

                def update_actor(self, data):
                    assert set(data["response_mask"].flatten().tolist()) <= {0, 1}
                    expected = 4 if request.get("algorithm") != "codapo" or not state.updates else 8
                    assert torch.count_nonzero(data["advantages"]) == expected
                    assert "ground_truth" not in data.keys()
                    if state.fail == "update":
                        raise RuntimeError("mock GPU actor update failed")
                    before = state.value.detach().clone()
                    extra_metrics = {}
                    if request.get("algorithm") == "opd":
                        from verl.trainer.distillation.losses import distillation_ppo_loss
                        from verl.utils.config import omega_conf_to_dataclass
                        from verl.workers.config import ActorConfig

                        assert data["teacher_ids"].is_nested and data["teacher_logprobs"].is_nested
                        assert state.teacher_events[-2:] == ["sleep", "sleep"]
                        values = []
                        for ids in data["input_ids"].unbind():
                            assert len(ids) == 4
                            values.append(
                                torch.cat(
                                    (
                                        torch.zeros(1),
                                        -0.25 + state.value * (ids[2:3] - 3),
                                        -0.5 + state.value,
                                        torch.zeros(1),
                                    )
                                )
                            )
                        logs = torch.nested.as_nested_tensor(values, layout=torch.jagged)
                        tu.assign_non_tensor(
                            data, dp_size=1, batch_num_tokens=None, global_batch_size=None
                        )
                        loss, native_metrics = distillation_ppo_loss(
                            ActorConfig(
                                strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=2
                            ),
                            omega_conf_to_dataclass(state.trainers[-1].config.distillation),
                            {"log_probs": logs},
                            data,
                        )
                        extra_metrics.update(
                            {
                                name: native_metrics[name]
                                for name in ("actor/pg_loss", "distillation/loss")
                            }
                        )
                    else:
                        signal = (data["advantages"] * data["responses"].float()).mean().detach()
                        loss = -state.value.sum() * signal
                    loss.backward()
                    norm = float(state.value.grad.abs().max())
                    with torch.no_grad():
                        state.value -= request["learning_rate"] * state.value.grad
                    state.value.grad = None
                    state.updates.append((before, state.value.detach().clone()))
                    return tu.get_tensordict(
                        {},
                        non_tensor_dict={
                            "metrics": {
                                "loss": [float(loss.detach())],
                                "grad_norm": [norm],
                                "lr": [request["learning_rate"]],
                                "mfu": [0.0],
                                **extra_metrics,
                            }
                        },
                    )

                def save_checkpoint(
                    self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None
                ):
                    assert hdfs_path is None and global_step in {1, 2}
                    destination = Path(local_path) / "huggingface"
                    shutil.copytree(baseline.verify(), destination)
                    save_file(
                        {"mock_actor.weight": state.value.detach().clone()},
                        destination / "model.safetensors",
                    )

            def register_worker(self, config):
                self.role_worker_mapping[Role.ActorRollout] = ActorWorker
                self.mapping[Role.ActorRollout] = "global_pool"
                return ActorWorker, object

            def workers(trainer):
                assert issubclass(server_module.vLLMReplica, runner.HebeVLLMReplica)
                state.trainers.append(trainer)
                trainer.actor_rollout_wg = ActorWorker()
                server = object.__new__(runner.HebeVLLMHttpServer)
                server.engine = SimpleNamespace(
                    shutdown=lambda: state.events.append("engine.shutdown")
                )
                handle = SimpleNamespace(
                    shutdown_engine=SimpleNamespace(remote=lambda: reply(server.shutdown_engine))
                )
                trainer.llm_server_manager = SimpleNamespace(
                    get_client=TokenClient,
                    server_handles=[handle],
                )
                trainer.checkpoint_manager = SimpleNamespace(
                    update_weights=lambda step: state.events.append(("sync", step)),
                    sleep_replicas=lambda: state.events.append("replicas.sleep"),
                )
                if request.get("algorithm") == "opd":

                    class TeacherReplica:
                        async def wake_up(self):
                            state.teacher_events.append("wake")

                        async def sleep(self):
                            state.teacher_events.append("sleep")

                    class TeacherClient:
                        async def generate(self, *, prompt_ids, sampling_params, **kwargs):
                            assert state.teacher_events[-2:] == ["wake", "wake"]
                            assert sampling_params["prompt_logprobs"] == 0
                            assert sampling_params["temperature"] == 1.0
                            assert sampling_params["max_tokens"] == 1
                            state.teacher_prompts.append(prompt_ids)
                            return SimpleNamespace(
                                extra_fields={
                                    "prompt_ids": [[token] for token in [*prompt_ids[1:], 0]],
                                    "prompt_logprobs": [[-1.5], [-0.1], [-0.2], [0.0]],
                                }
                            )

                    state.teacher_events = []
                    state.teacher_prompts = []
                    from verl.utils.config import omega_conf_to_dataclass

                    native_config = omega_conf_to_dataclass(trainer.config.distillation)
                    (teacher_key,) = native_config.teacher_models
                    trainer.distillation_config = native_config
                    trainer.teacher_model_manager = SimpleNamespace(
                        get_client=lambda: {teacher_key: TeacherClient()},
                        teacher_model_managers={
                            teacher_key: SimpleNamespace(
                                rollout_replicas=[TeacherReplica(), TeacherReplica()]
                            )
                        },
                    )
                if state.fail == "initialize":
                    raise RuntimeError("mock GPU worker initialization failed")

            from transformers import AutoTokenizer

            def load_tokenizer(directory, *, local_files_only, trust_remote_code):
                assert directory == baseline.verify()
                assert local_files_only is True and trust_remote_code is False
                return Tokenizer()

            def mock_identity():
                state.events.append("mock.source_admission")
                return {
                    "test_validation": {
                        "mode": "mock",
                        "source_admission": False,
                        "gpu_workers": False,
                        "real_model": False,
                    },
                }

            patch.setattr(grpo, "verify_runtime", mock_identity)
            patch.setattr(
                grpo,
                "preflight_training",
                lambda algorithm, *, lora: state.events.append(("mock_preflight", algorithm, lora)),
            )
            patch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
            patch.setattr(BaseTaskRunner, "add_actor_rollout_worker", register_worker)
            patch.setattr(RayPPOTrainer, "init_workers", workers)
            patch.setattr(torch.cuda, "device_count", lambda: 1)
            patch.setenv("CUDA_VISIBLE_DEVICES", "0")
            patch.setattr(ray, "init", initialize)
            patch.setattr(ray, "shutdown", shutdown)
            patch.setattr(ray, "is_initialized", lambda: state.initialized)
            patch.setattr(ray, "remote", remote)
            patch.setattr(ray, "get", get)
            patch.setattr(
                ray,
                "cancel",
                lambda reference, *, force: state.cancelled.append((reference, force)),
            )
            patch.setattr(tempfile, "tempdir", str(tmp_path))
            state.request, state.baseline, state.runner = request, baseline, runner
            state.sampling_timeout = ray.exceptions.GetTimeoutError
            yield state
            assert server_module.vLLMReplica is NativeReplica
    finally:
        for trainer in state.trainers:
            trainer._shutdown_dump_executor()
        sys.modules.pop(runner_name, None)
        if old_runner is not _MISSING:
            sys.modules[runner_name] = old_runner
        if old_runner_attribute is _MISSING:
            if hasattr(package, "grpo_runner"):
                delattr(package, "grpo_runner")
        else:
            package.grpo_runner = old_runner_attribute
        assert sys.modules.get(runner_name, _MISSING) is old_runner
        assert getattr(package, "grpo_runner", _MISSING) is old_runner_attribute
        assert sys.modules.get(gpu_name, _MISSING) is old_gpu
        assert sys.modules.get(gpu_name + ".vllm_async_server", _MISSING) is old_server
        assert getattr(rollout_package, "vllm_rollout", _MISSING) is old_gpu_attribute
        assert AgentRegistry._registry is original_agents
        assert AgentRegistry._registry == original_agent_entries


def test_two_round_grpo_request_uses_real_diana_contracts_and_publishes_checkpoints(
    mock_grpo_runtime,
):
    state = mock_grpo_runtime
    result = grpo.run_request(state.request)
    output = Path(state.request["output_dir"])
    first = ModelCheckpoint.from_dict(json.loads((output / "models/step-1.json").read_text()))
    final = ModelCheckpoint.from_dict(result["checkpoint"])
    state.baseline.verify()
    first.verify()
    final.verify()
    assert result["completed_steps"] == 2 and result["status"] == "complete"
    assert result["runtime"]["test_validation"]["mode"] == "mock"
    assert result["runtime"]["test_validation"]["source_admission"] is False
    assert "mock.source_admission" in state.events
    assert (
        len(
            {
                state.baseline.policy.weights_digest,
                first.policy.weights_digest,
                final.policy.weights_digest,
            }
        )
        == 3
    )
    assert [item["policy"] for item in result["rounds"]] == [
        asdict(state.baseline.policy),
        asdict(first.policy),
    ]
    assert [item["policy_publication"] for item in result["rounds"]] == [
        "step-1-sync-2",
        "step-2-sync-4",
    ]
    assert len(state.prompts) == 4 and len(state.updates) == 2
    assert all(not torch.equal(before, after) for before, after in state.updates)
    for step in (1, 2):
        batch_path = output / "sampling" / f"step-{step}" / "batch.json"
        batch = TrainingBatch.from_dict(json.loads(batch_path.read_text()))
        batch.validate_for("grpo")
        assert sorted(sample.reward for sample in batch.samples) == [0.0, 1.0]
        ordered = sorted(batch.samples, key=lambda sample: sample.sample_index)
        assert [sample.turns[0].response_token_ids for sample in ordered] == [(3, 9), (4, 9)]
        assert all(sample.turns[0].prompt_token_ids == (1, 2) for sample in ordered)
        assert all(sample.turns[0].behavior_log_probs == (-0.25, -0.5) for sample in ordered)
        assert "PRIVATE_GOLD" not in batch_path.read_text()
        assert (output / f"numeric-step-{step}.npz").is_file()
    assert state.events.count("engine.shutdown") == 1
    assert state.events[-1] == "ray.shutdown" and state.initialized is False


@pytest.mark.parametrize(
    "failure", ["initialize", "sampling", "runtime_identity", "likelihood", "update"]
)
def test_failed_mock_grpo_never_publishes_completion_and_closes_owned_runtime(
    mock_grpo_runtime, failure
):
    state = mock_grpo_runtime
    state.fail = failure
    expected, message = {
        "initialize": (RuntimeError, "mock GPU worker initialization failed"),
        "sampling": (state.sampling_timeout, "mock sampling deadline"),
        "runtime_identity": (RuntimeError, "Diana sampling runtime differs"),
        "likelihood": (ValueError, "logprob disagreement"),
        "update": (RuntimeError, "mock GPU actor update failed"),
    }[failure]
    with pytest.raises(expected, match=message):
        grpo.run_request(state.request)
    output = Path(state.request["output_dir"])
    assert not (output / "result.json").exists()
    assert not (output / "models/step-1.json").exists()
    assert state.updates == []
    assert state.events.count("engine.shutdown") == 1
    assert state.events[-1] == "ray.shutdown" and state.initialized is False
    if failure == "sampling":
        assert len(state.cancelled) == 1 and state.cancelled[0][1] is True
    if failure in {"likelihood", "update"}:
        assert (output / "numeric-step-1.npz").is_file()


def test_opencode_fp32_recipe_is_resolved_before_mock_ray_startup(mock_grpo_runtime):
    from omegaconf import OmegaConf

    state = mock_grpo_runtime
    state.request["harness"] = {"name": "hebe_opencode"}
    state.fail = "ray_initialize"
    with pytest.raises(RuntimeError, match="mock Ray initialization failed"):
        grpo.run_request(state.request)
    output = Path(state.request["output_dir"])
    config = OmegaConf.load(output / "resolved-config.yaml")
    assert config.actor_rollout_ref.rollout.dtype == "float32"
    assert config.actor_rollout_ref.rollout.enable_prefix_caching is False
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == 2
    assert config.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "fp32"
    assert config.actor_rollout_ref.model.override_config.attn_implementation == "sdpa"
    assert state.environment["VLLM_ATTENTION_BACKEND"] == "FLEX_ATTENTION"
    assert state.environment["NVIDIA_TF32_OVERRIDE"] == "0"
    assert state.environment["TRITON_F32_DEFAULT"] == "ieee"
    assert not (output / "result.json").exists()
    assert state.trainers == [] and state.initialized is False
    assert state.events[-1] == "ray.shutdown"


@pytest.mark.parametrize("propagation", ["decay", "pagerank", "bfs_ppr"])
def test_rewardflow_uses_real_diana_capture_and_native_training_loop(
    mock_grpo_runtime, propagation
):
    import numpy as np

    pytest.importorskip("networkx")
    state = mock_grpo_runtime
    state.request.update(algorithm="rewardflow", rewardflow={"propagation": propagation})
    result = grpo.run_request(state.request)
    output = Path(state.request["output_dir"])
    assert result["algorithm"] == "rewardflow"
    assert len(state.updates) == 2
    for step in (1, 2):
        capture = output / "sampling" / f"step-{step}" / "rewardflow.json"
        assert all(item["environment"] == "identity" for item in json.loads(capture.read_text()))
        with np.load(output / f"numeric-step-{step}.npz") as numeric:
            np.testing.assert_array_equal(
                numeric["advantages"],
                numeric["rewardflow_episode_advantage"] + numeric["rewardflow_step_advantage"],
            )
            assert sorted(numeric["token_level_rewards"].sum(-1)) == [0, 1]
        assert result["metrics"][step - 1]["data"]["rewardflow/graph_groups"] == 1


@pytest.mark.parametrize("use_task_rewards", [False, True])
def test_opd_calls_pinned_loss_after_teacher_sleep(mock_grpo_runtime, use_task_rewards):
    import numpy as np

    state = mock_grpo_runtime
    state.request.update(
        algorithm="opd",
        opd={
            "teacher": asdict(state.baseline),
            "teacher_replicas": 1,
            "use_task_rewards": use_task_rewards,
        },
    )
    result = grpo.run_request(state.request)
    assert result["algorithm"] == "opd"
    assert len(state.updates) == 2
    assert all(not torch.equal(before, after) for before, after in state.updates)
    first_metrics = result["metrics"][0]["data"]
    expected_gradient = 0.0107235759 if use_task_rewards else 0.1875
    assert first_metrics["actor/grad_norm"] == pytest.approx(expected_gradient, abs=1e-6)
    for record in result["metrics"]:
        metrics = record["data"]
        expected = metrics["actor/distillation/loss"]
        if use_task_rewards:
            expected += metrics["actor/pg_loss"]
        assert metrics["actor/loss"] == pytest.approx(expected, abs=1e-6)
    assert state.teacher_events == ["wake", "wake", "sleep", "sleep"] * 2
    assert state.teacher_prompts == [[1, 2, 3, 9], [1, 2, 4, 9]] * 2
    for step in (1, 2):
        output = Path(state.request["output_dir"])
        with np.load(output / f"numeric-step-{step}.npz") as numeric:
            assert sorted(numeric["token_level_rewards"].sum(-1)) == [0, 1]
            width = numeric["prompts"].shape[1]
            assert (
                numeric["teacher_ids"][:, width - 1 : width + 1, 0] == numeric["responses"][:, :2]
            ).all()
            assert np.count_nonzero(numeric["advantages"]) == 4
        assert result["metrics"][step - 1]["data"]["opd/teacher_scored_rows"] == 2
        assert "actor/distillation/loss" in result["metrics"][step - 1]["data"]


def test_two_round_codapo_focuses_fresh_diana_groups_on_updated_policy(mock_grpo_runtime):
    import numpy as np

    state = mock_grpo_runtime
    state.request.update(algorithm="codapo", codapo={"percentile": 0.75, "repeat_count": 4})
    state.request["sampling_plan"]["task_ids"] = ("task", "easy")
    state.request["training_envelope"]["configuration"]["benchmark_config"]["problems"].append(
        {"id": "easy", "problem": "Other public question", "answer": "wrong"}
    )
    result = grpo.run_request(state.request)
    first, second = result["rounds"]
    assert result["algorithm"] == "codapo"
    assert first["dispatch_task_ids"] == ["task", "easy"]
    assert second["dispatch_task_ids"] == ["task", "task"]
    final = ModelCheckpoint.from_dict(result["checkpoint"])
    assert (
        len(
            {
                first["policy"]["weights_digest"],
                second["policy"]["weights_digest"],
                final.policy.weights_digest,
            }
        )
        == 3
    )
    assert first["policy_publication"] == "step-1-sync-2"
    assert second["policy_publication"] == "step-2-sync-4"
    assert [row[1] for row in state.dispatches] == ["task", "task", "easy", "easy"] + ["task"] * 4
    assert len({row[0] for row in state.dispatches}) == len(state.dispatches) == 8
    assert len({row[2] for row in state.dispatches}) == 8
    assert len({episode["group_id"] for episode in second["episodes"]}) == 2
    assert len({episode["trajectory_id"] for episode in second["episodes"]}) == 4
    assert len(first["captures"]) == 1 and len(second["captures"]) == 2
    assert len(state.updates) == 2
    assert all(not torch.equal(before, after) for before, after in state.updates)
    metrics = [record["data"] for record in result["metrics"]]
    assert metrics[0]["episode/codapo_selected_count"] == 1
    assert metrics[1]["episode/codapo_reorganized_count"] == 2
    assert all(record["episode/codapo_weight_mean"] > 0.1 for record in metrics)
    output = Path(state.request["output_dir"])
    for step, summary in enumerate(result["rounds"], 1):
        for capture in summary["captures"]:
            path = output / "sampling" / f"step-{step}" / capture["batch_path"]
            batch = TrainingBatch.from_dict(json.loads(path.read_text()))
            batch.validate_for("codapo")
            assert "PRIVATE_GOLD" not in path.read_text()
        with np.load(output / f"numeric-step-{step}.npz", allow_pickle=False) as evidence:
            assert set(evidence["task_id"]) == set(summary["dispatch_task_ids"])
            assert evidence["is_success_terminal"].dtype == np.bool_
            mask = evidence["response_mask"].astype(bool)
            assert np.array_equal(
                evidence["old_log_probs"][mask], evidence["rollout_log_probs"][mask]
            )
            assert not evidence["advantages"][~mask].any()
    final.verify()
    assert state.events[-2:] == ["engine.shutdown", "ray.shutdown"]

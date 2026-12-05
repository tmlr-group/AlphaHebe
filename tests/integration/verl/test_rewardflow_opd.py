"""Token-bound RewardFlow and native verl OPD adapter contracts on CPU."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.training.rewardflow import (
    SCHEMA,
    project_rewardflow,
    turn_digest,
)
from alphahebe.optimization.lifecycle.contracts.sampling import (
    TokenTurn,
    TrainingBatch,
    TrainingSample,
)
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from alphahebe.optimization.methods.model.opd.config import OPDConfig
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig

torch = pytest.importorskip("torch")
pytest.importorskip("verl")


@pytest.mark.parametrize("mode", ["decay", "pagerank", "bfs_ppr"])
def test_rewardflow_binds_success_and_terminal_observations_to_real_turns(mode):
    pytest.importorskip("networkx")
    from alphahebe.artifacts.model import PolicyIdentity
    from alphahebe.backends.verl.on_policy.rewardflow import prepare_rewardflow
    from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan

    policy = PolicyIdentity("a" * 64, "b" * 64, "c" * 64)
    plan = SamplingPlan("round", policy, ("mixed", "failed"), 2, 6, 1.0, 0)
    turn = TokenTurn((1, 2), (3, 4, 9), (1, 0, 1), (-1.0, 0.0, -1.0))
    samples = tuple(
        TrainingSample("round", task, i, policy, (turn,), reward, success)
        for task, i, reward, success in (
            ("mixed", 0, 0.0, True),
            ("mixed", 1, 0.7, False),
            ("failed", 0, 0.7, False),
            ("failed", 1, 0.0, False),
        )
    )
    batch = TrainingBatch(plan, samples)
    batch.validate_for("rewardflow")
    records = []
    for sample in samples:
        state = {
            "token_sha256": turn_digest(turn),
            "observation": "Start",
            "action": "buy",
            "action_span": [0, 1],
            "is_env_action_valid": sample.task_id != "mixed" or sample.success,
            "is_valid": False,  # A formatting flag has no authority over graph edges.
            "reward": sample.reward,
        }
        capture = {"schema": SCHEMA, "environment": "webshop", "turns": [state]}
        if sample.sample_index == 0:
            capture["terminal_observation"] = "Receipt"
        records.append(
            {
                "task_id": sample.task_id,
                "sample_index": sample.sample_index,
                "metadata": {"hebe_rewardflow": capture},
            }
        )
    groups = {"mixed": "group-a", "failed": "group-b"}
    captures = project_rewardflow(records[::-1], batch)
    rows, metrics = prepare_rewardflow(
        samples, captures, groups, RewardFlowConfig(propagation=mode)
    )
    assert len(rows) == 4
    assert rows[0][2] > 0 and rows[1][2] == 0
    assert rows[2][1:3] == rows[3][1:3] == (0.0, 0.0)
    assert metrics["rewardflow/graph_groups"] == 2
    assert metrics["rewardflow/invalid_env_edges_pruned"] == 1
    assert metrics["rewardflow/synthetic_terminal_states"] == 2
    captures[0]["turns"][0]["action_span"] = [0, 2]
    with pytest.raises(ValueError, match="sampled response tokens"):
        project_rewardflow(records, batch)
    records[0]["metadata"] = {}
    with pytest.raises(ValueError, match="metadata"):
        project_rewardflow(records, batch)
    with pytest.raises(ValueError, match="explicit task success"):
        TrainingBatch(plan, (replace(samples[0], success=None), *samples[1:])).validate_for(
            "rewardflow"
        )


def test_opd_composes_native_config_and_shared_pool(tmp_path):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from verl.experimental.teacher_loop.teacher_manager import _get_teacher_sampling_params
    from verl.trainer.ppo.ray_trainer import Role
    from verl.utils.config import omega_conf_to_dataclass

    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.backends.verl.on_policy.opd import opd_overrides, shared_pool
    from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan

    for name in ("config.json", "tokenizer.json", "template", "model.safetensors"):
        (tmp_path / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        tmp_path,
        format="huggingface",
        tokenizer_files=("tokenizer.json",),
        template_files=("template",),
    )
    settings = OPDConfig(checkpoint, 2, teacher_max_model_len=5632, use_task_rewards=True)
    plan = SamplingPlan("round", checkpoint.policy, ("task",), 2, 512, 0.7, 0)
    request = ModelTrainingRequest("opd", checkpoint, plan, 2, 0.00001, 1, 512, opd=settings)
    assert ModelTrainingRequest.from_dict(request.to_dict()) == request
    assert "opd" not in replace(request, algorithm="grpo", opd=None).to_dict()
    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="grpo")
    overrides = opd_overrides(settings, tmp_path, 2, 1024, 1)
    for key, value in {
        **overrides,
        "trainer.n_gpus_per_node": 2,
        "data.max_prompt_length": 512,
        "data.max_response_length": 512,
    }.items():
        OmegaConf.update(config, key, value, force_add=True)
    native = omega_conf_to_dataclass(config.distillation)
    (teacher,) = native.teacher_models.values()
    assert config.algorithm.adv_estimator == "grpo"
    assert config.actor_rollout_ref.actor.strategy == "fsdp2"
    assert config.actor_rollout_ref.actor.fsdp_config.offload_policy is True
    assert config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.4
    assert teacher.world_size == 2 and teacher.inference.gpu_memory_utilization == 0.25
    assert teacher.inference.max_model_len == 5632
    assert native.distillation_loss.use_task_rewards is True
    assert _get_teacher_sampling_params(teacher, native.distillation_loss) == {
        "max_tokens": 1,
        "temperature": 1.0,
        "prompt_logprobs": 0,
        "detokenize": False,
    }
    pool = shared_pool(config, {Role.ActorRollout: "global_pool"})
    assert pool.resource_pool_spec == {"global_pool": [2]}
    assert pool.mapping[Role.TeacherModel] == pool.mapping[Role.ActorRollout]
    assert pool.max_colocate_count == 3
    with pytest.raises(ValueError, match="exactly cover"):
        opd_overrides(settings, tmp_path, 4, 1024, 1)
    with pytest.raises(ValueError, match="generated token"):
        opd_overrides(settings, tmp_path, 2, 5632, 1)
    OmegaConf.update(config, "distillation.teacher_models.extra", {}, force_add=True)
    with pytest.raises(ValueError, match="single teacher"):
        shared_pool(config, {Role.ActorRollout: "global_pool"})


@pytest.mark.parametrize("teacher_context", [8, 16, 128, 5632])
def test_opd_teacher_scheduler_accepts_short_contexts(tmp_path, teacher_context):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from vllm.config.scheduler import SchedulerConfig

    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.backends.verl.on_policy.opd import opd_overrides

    for name in ("config.json", "tokenizer.json", "template", "model.safetensors"):
        (tmp_path / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        tmp_path,
        format="huggingface",
        tokenizer_files=("tokenizer.json",),
        template_files=("template",),
    )
    settings = OPDConfig(checkpoint, 1, teacher_max_model_len=teacher_context)
    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="grpo")
    for key, value in opd_overrides(settings, tmp_path, 1, teacher_context - 1, 1).items():
        OmegaConf.update(config, key, value, force_add=True)
    inference = config.distillation.teacher_models.teacher_model.inference
    scheduler = SchedulerConfig(
        is_encoder_decoder=False,
        max_model_len=inference.max_model_len,
        max_num_batched_tokens=inference.max_num_batched_tokens,
        max_num_seqs=inference.max_num_seqs,
        enable_chunked_prefill=False,
    )
    assert scheduler.max_num_seqs <= settings.max_inflight_requests


class Replica:
    def __init__(self, *, wake_error=False, sleep_error=False):
        self.awake = False
        self.events = []
        self.wake_error = wake_error
        self.sleep_error = sleep_error

    async def wake_up(self):
        self.events.append("wake")
        self.awake = True
        if self.wake_error:
            raise RuntimeError("partial wake")

    async def sleep(self):
        self.events.append("sleep")
        self.awake = False
        if self.sleep_error:
            raise RuntimeError("cleanup error")

    async def abort_all_requests(self):
        self.events.append("abort")


def token_batch():
    from verl import DataProto

    return DataProto.from_dict(
        {
            "prompts": torch.tensor([[0, 1, 2], [1, 3, 2], [0, 1, 2]]),
            "responses": torch.tensor([[4, 7, 9], [5, 9, 0], [4, 7, 9]]),
            "attention_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]]
            ),
            "response_mask": torch.tensor([[1, 0, 1], [1, 1, 0], [0, 0, 0]]),
            "token_level_rewards": torch.tensor(
                [[0.0, 0.0, 1.0], [0.0, 0.7, 0.0], [0.0, 0.0, 0.0]]
            ),
        }
    )


@pytest.mark.parametrize(
    "failure", [None, "partial wake", "rpc", "wrong target", "timeout", "cancel"]
)
def test_opd_scores_exact_tokens_and_cleans_up(failure):
    from alphahebe.backends.verl.on_policy.opd import score_teacher

    first = Replica(sleep_error=failure == "rpc")
    second = Replica(wake_error=failure == "partial wake")
    seen = []

    async def compute(*, sequence_ids):
        assert first.awake and second.awake
        seen.append(sequence_ids)
        if failure == "rpc":
            raise ValueError("primary RPC failure")
        if failure == "cancel":
            raise asyncio.CancelledError()
        if failure == "timeout":
            await asyncio.sleep(10)
        ids = [*sequence_ids[1:], 0]
        if failure == "wrong target":
            ids[1] += 1
        return torch.tensor(ids)[:, None], torch.tensor([-1.5] * (len(ids) - 1) + [0.0])[:, None]

    batch = token_batch()
    reward = batch.batch["token_level_rewards"].clone()
    settings = SimpleNamespace(phase_timeout_seconds=0.03, max_inflight_requests=2)
    scorer = SimpleNamespace(compute_teacher_logprobs_single=compute)
    if failure is None:
        for _ in range(3):
            assert (
                score_teacher(batch, scorer, [first, second], settings, 0)[
                    "opd/teacher_scored_rows"
                ]
                == 2
            )
        assert seen == [[1, 2, 4, 7, 9], [1, 3, 2, 5, 9]] * 3
        assert batch.batch["teacher_ids"].squeeze(-1).tolist() == [
            [0, 2, 4, 7, 9, 0],
            [3, 2, 5, 9, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ]
        assert first.events == second.events == ["wake", "sleep"] * 3
    else:
        errors = {
            "partial wake": (RuntimeError, "partial wake"),
            "rpc": (ValueError, "primary RPC failure"),
            "wrong target": (ValueError, "causal targets"),
            "timeout": (TimeoutError, None),
            "cancel": (asyncio.CancelledError, None),
        }
        error, message = errors[failure]
        with pytest.raises(error, match=message):
            score_teacher(batch, scorer, [first, second], settings, 0)
        assert "teacher_ids" not in batch.batch
        expected = ["wake", "sleep"] if failure == "partial wake" else ["wake", "abort", "sleep"]
        assert first.events == second.events == expected
    assert not first.awake and not second.awake
    torch.testing.assert_close(batch.batch["token_level_rewards"], reward)

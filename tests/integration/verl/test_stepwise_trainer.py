"""Constructed CPU workers exercise the owned fit loop and native GRPO math.

No model, Ray actor or GPU worker is started. Real DataProto, token-row assembly,
padding and native advantage computation run against explicit sample fixtures;
this proves their integration and ordering, not numerical training parity.
"""

from types import SimpleNamespace

import pytest

from alphahebe.backends.verl.rollouts.publication import RolloutPublication
from alphahebe.backends.verl.rollouts.rollout_tensors import build_rollout_row, stack_to_dataproto

np = pytest.importorskip("numpy")
module = pytest.importorskip(
    "alphahebe.backends.verl.on_policy.trainer",
    reason="the pinned trainer's optional CPU import dependencies are required",
    exc_type=ImportError,
)
torch = pytest.importorskip("torch")
OmegaConf = pytest.importorskip("omegaconf").OmegaConf
DataProto = pytest.importorskip("verl").DataProto


@pytest.mark.parametrize(
    "samples,balance,has_rewards", [(2, False, True), (3, True, True), (2, False, False)]
)
def test_real_token_rows_keep_native_grpo_math_and_update_publication_order(
    monkeypatch, samples, balance, has_rewards
):
    events, logs = [], []
    trainer = object.__new__(module.StepwisePPOTrainer)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "constructed-cpu-contract",
                "experiment_name": "fit",
                "logger": [],
                "total_epochs": 1,
                "val_before_train": False,
                "balance_batch": balance,
                "critic_warmup": 0,
                "save_freq": 1,
                "test_freq": -1,
            },
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 2 if samples == 2 else 4},
                "rollout": {"n": 1, "temperature": 0.7},
            },
            "algorithm": {
                "adv_estimator": "grpo",
                "gamma": 1.0,
                "lam": 1.0,
                "norm_adv_by_std_in_grpo": True,
                "use_kl_in_reward": False,
            },
        }
    )
    trainer._codapo = None
    trainer.total_training_steps = 1
    trainer.use_reference_policy = trainer.use_critic = False
    trainer.rollout_publication = RolloutPublication("fixture-model", "fixture-tokenizer")
    trainer._rollout_sync_count = 0
    trainer.train_dataloader = [
        {"dummy_tensor": torch.zeros(1, 1), "task_id": np.array(["task"], dtype=object)}
    ]
    trainer._load_checkpoint = lambda: events.append("load")
    trainer._save_checkpoint = lambda: events.append("save")
    trainer.checkpoint_manager = SimpleNamespace(
        update_weights=lambda step: events.append(("sync", step)),
        sleep_replicas=lambda: events.append("sleep"),
    )

    class Tracking:
        def __init__(self, **kwargs):
            pass

        def log(self, data, step):
            events.append(("log", step))
            logs.append(data)

    monkeypatch.setattr(module, "Tracking", Tracking)

    def collect(*, gen_batch, envs, is_train):
        events.append(("collect", trainer.rollout_publication.weights_version))
        assert envs is None and is_train is True
        assert gen_batch.non_tensor_batch["task_id"].tolist() == ["task"]
        group = gen_batch.non_tensor_batch["uid"][0]
        rows = [
            build_rollout_row(
                prompt_ids=[1, 2],
                response_ids=[3, 4],
                response_mask=[1, 1],
                prompt_length=3,
                response_length=3,
                pad_token_id=0,
                response_logprobs=[-0.1, -0.2],
                reward_score=float(index) if has_rewards else None,
            )
            for index in range(samples)
        ]
        return stack_to_dataproto(
            rows,
            provenances=[trainer.rollout_publication] * samples,
            non_tensors={
                "uid": np.array([group] * samples, dtype=object),
                "traj_uid": np.array([f"sample-{index}" for index in range(samples)], dtype=object),
            },
        )

    trainer.traj_collector = SimpleNamespace(multi_turn_loop=collect)

    def old_logprobs(batch):
        events.append("old_logprobs")
        assert batch.meta_info["temperature"] == 0.7
        return DataProto.from_dict(
            {
                "old_log_probs": batch.batch["rollout_log_probs"].clone(),
                "entropys": torch.zeros_like(batch.batch["rollout_log_probs"]),
            }
        ), None

    trainer._compute_old_log_prob = old_logprobs

    def reorder(batch, *, metrics):
        events.append("balance")
        batch.reorder(torch.tensor([3, 0, 2, 1]))

    trainer._balance_batch = reorder
    native_advantage = trainer._compute_advantage

    def advantage(batch, batch_idx, metrics):
        events.append("advantage")
        assert batch_idx == 0
        return native_advantage(batch, batch_idx, metrics)

    trainer._compute_advantage = advantage

    def actor(batch):
        events.append("actor")
        assert "entropys" not in batch.batch
        rewards = torch.arange(samples, dtype=torch.float32)
        expected = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        for index, identity in enumerate(batch.non_tensor_batch["traj_uid"]):
            if str(batch.non_tensor_batch["uid"][index]).startswith("__pad_"):
                assert not batch.batch["response_mask"][index].any()
                assert not batch.batch["advantages"][index].any()
            else:
                sample = int(identity.rsplit("-", 1)[1])
                assert torch.allclose(
                    batch.batch["advantages"][index],
                    expected[sample] * batch.batch["response_mask"][index],
                )
        return SimpleNamespace(meta_info={"metrics": {"actor/constructed_loss": [0.0]}})

    trainer._update_actor = actor
    if not has_rewards:
        with pytest.raises(ValueError, match="explicit rm_scores"):
            trainer.fit()
        assert events == [
            "load",
            ("sync", 0),
            ("sync", 1),
            ("collect", "step-1-sync-2"),
            "sleep",
        ]
        assert logs == []
        return
    trainer.fit()

    expected_events = [
        "load",
        ("sync", 0),
        ("sync", 1),
        ("collect", "step-1-sync-2"),
        "sleep",
        *(["balance"] if balance else []),
        "old_logprobs",
        "advantage",
        "actor",
        ("sync", 1),
        "save",
        ("log", 1),
    ]
    assert events == expected_events
    assert trainer.rollout_publication.weights_version == "step-1-sync-3"
    assert logs[0]["episode/num_trajectories"] == samples


def test_init_workers_retains_only_publication_not_an_apollo_generation_adapter(monkeypatch):
    trainer = object.__new__(module.StepwisePPOTrainer)
    trainer.config = OmegaConf.create({"actor_rollout_ref": {"model": {"path": "local-model"}}})
    trainer.tokenizer = SimpleNamespace(name_or_path="local-tokenizer", chat_template="template")
    monkeypatch.setattr(module.RayPPOTrainer, "init_workers", lambda self: None)

    trainer.init_workers()

    assert trainer.rollout_publication.policy_model == "local-model"
    assert trainer.rollout_publication.weights_version == ""
    assert not hasattr(trainer, "_generation_backend")

"""Native HF training configuration/dispatch, with GPU allocation mocked explicitly."""

import importlib

import pytest

pytest.importorskip("hydra")
pytest.importorskip("ray")
pytest.importorskip("verl")


def test_hf_configuration_preserves_consumed_defaults_and_overrides(monkeypatch):
    from hydra import compose, initialize_config_module

    monkeypatch.setenv("AA_MODEL_PATH", "/fixture/model")
    monkeypatch.setenv("AA_TRAIN_FILES", "/fixture/train.parquet")
    monkeypatch.setenv("AA_VAL_FILES", "/fixture/val.parquet")
    with initialize_config_module("alphahebe.backends.verl.configs", version_base=None):
        config = compose(
            "hf_grpo", overrides=["actor_rollout_ref.rollout.engine_kwargs.max_wait_ms=2"]
        )
    assert config.actor_rollout_ref.model.path == "/fixture/model"
    assert config.data.train_files == "/fixture/train.parquet"
    assert config.data.val_files == "/fixture/val.parquet"
    assert config.actor_rollout_ref.model.use_remove_padding is False
    assert config.actor_rollout_ref.rollout.name == "hf"
    assert config.actor_rollout_ref.rollout.n == 8
    assert config.actor_rollout_ref.rollout.engine_kwargs.max_batch_size == 16
    assert config.actor_rollout_ref.rollout.engine_kwargs.max_wait_ms == 2
    assert config.algorithm.adv_estimator == "grpo"
    assert config.trainer.n_gpus_per_node == 2
    assert config.trainer.total_training_steps == 2
    assert "alphaapollo" not in config


@pytest.mark.parametrize("existing", [None, "0"])
def test_hf_dispatch_selects_native_runner_and_preserves_explicit_transport(monkeypatch, existing):
    import ray
    from omegaconf import OmegaConf

    from alphahebe.backends.verl.on_policy.hf_task_runner import HFTaskRunner
    from alphahebe.backends.verl.on_policy.hf_training import run_hf_training
    from alphahebe.backends.verl.runtime import provenance

    parent = importlib.import_module("verl.trainer.main_ppo")
    reward = importlib.import_module("verl.experimental.reward_loop")
    device = importlib.import_module("verl.utils.device")
    events = []
    # Native source admission has its own real-Git positive/negative contracts.
    # This fixture exercises dispatch with allocation and admission doubled.
    monkeypatch.setattr(provenance, "verify_runtime", lambda: events.append(("verified", None)))
    config = OmegaConf.create({"trainer": {"n_gpus_per_node": 2, "nnodes": 1}})
    if existing is None:
        monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    else:
        monkeypatch.setenv("NCCL_P2P_DISABLE", existing)
    monkeypatch.setattr(device, "auto_set_device", lambda c: events.append(("device", c)))
    monkeypatch.setattr(reward, "migrate_legacy_reward_impl", lambda c: c)
    real_remote = ray.remote

    def remote(*args, **kwargs):
        # verl also uses @ray.remote during lazy imports. Intercept only the
        # driver launch exercised here, after leaving upstream decorators intact.
        if not args and kwargs == {"num_cpus": 1}:

            def decorate(cls):
                if cls is HFTaskRunner:
                    return kwargs, cls
                return real_remote(**kwargs)(cls)

            return decorate
        return real_remote(*args, **kwargs)

    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(parent, "run_ppo", lambda c, **kw: events.append(("run", c, kw)))
    run_hf_training(config)
    assert events[0] == ("verified", None)
    assert events[1] == ("device", config)
    assert events[2] == ("run", config, {"task_runner_class": ({"num_cpus": 1}, HFTaskRunner)})
    import os

    assert os.environ["NCCL_P2P_DISABLE"] == ("1" if existing is None else existing)


def test_hf_training_rejects_unverified_runtime_before_ray_allocation(monkeypatch):
    import ray

    from alphahebe.backends.verl.on_policy.hf_training import run_hf_training
    from alphahebe.backends.verl.runtime import provenance

    def reject():
        raise RuntimeError("verl import does not match the training pin")

    monkeypatch.setattr(provenance, "verify_runtime", reject)
    monkeypatch.setattr(
        ray, "remote", lambda **kw: pytest.fail("allocated Ray before verification")
    )
    with pytest.raises(RuntimeError, match="does not match the training pin"):
        run_hf_training(object())

"""Native training entry API; command parsing belongs to the Core application."""

NATIVE_TRAINING_API_VERSION = 1


def run_native_training(config):
    """Hydra entry point for AlphaApollo PPO training.

    Wires run_ppo(config, task_runner_class=ray.remote(NativeTaskRunner)).
    All heavy imports are inside this function so the module stays import-safe.

    Args:
        config: Hydra config loaded from the Learning-owned on-policy config package.
    """
    from alphahebe.integrations.apollo.runtime import require_runtime
    from alphahebe.integrations.verl.provenance import verify_runtime

    verify_runtime()
    require_runtime()

    import ray
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    from alphahebe.integrations.apollo.on_policy.task_runner import NativeTaskRunner

    # Mirrors verl's parent main(): device migration + reward-config migration must
    # run before run_ppo (see third_party/verl/verl/trainer/main_ppo.py:46-47).
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)

    runner_cls = ray.remote(num_cpus=1)(NativeTaskRunner)
    run_ppo(config, task_runner_class=runner_cls)

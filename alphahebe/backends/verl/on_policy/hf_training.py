"""Run native verl HF-rollout training with Hebe-owned worker selection.

No command-line parser or training libraries are imported until this API runs.
The Core application composes ``alphahebe.backends.verl.configs/hf_grpo``.
"""

from __future__ import annotations

HF_TRAINING_API_VERSION = 1


def run_hf_training(config):
    """Hydra entry: run verl PPO with HFTaskRunner (HF rollout for custom arches)."""
    from alphahebe.backends.verl.runtime.provenance import verify_runtime

    verify_runtime()

    import os

    import ray
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    from alphahebe.backends.verl.on_policy.hf_task_runner import HFTaskRunner
    from alphahebe.backends.verl.rollouts.hf_rollout_worker import ensure_hf_registered

    ensure_hf_registered()

    # Multi-GPU WAR: verl's global process-group init (engine_workers.py:88, called with
    # timeout_second=None so it NEVER times out) deadlocks on NCCL 2.27's P2P transport probe (one
    # rank's ncclCommInitRankConfig stalls mid-transport negotiation while the other completes — a
    # pure race). NCCL_P2P_DISABLE=1 forces SHM transport and sidesteps it. Auto-enable for >1 GPU
    # (the HF-rollout path targets custom/small models where SHM-vs-NVLink bandwidth is moot) unless
    # the user already set NCCL_P2P_DISABLE. Driver os.environ propagates to Ray workers (verified).
    n_gpus = int(getattr(config.trainer, "n_gpus_per_node", 1)) * int(
        getattr(config.trainer, "nnodes", 1)
    )
    if n_gpus > 1 and os.environ.get("NCCL_P2P_DISABLE") is None:
        os.environ["NCCL_P2P_DISABLE"] = "1"

    # Mirrors verl's parent main(): device + reward-config migration must run before run_ppo.
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)

    runner_cls = ray.remote(num_cpus=1)(HFTaskRunner)
    run_ppo(config, task_runner_class=runner_cls)

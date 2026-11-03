"""Canonical native task runner extends the pinned verl task runner."""


def test_apollo_task_runner_uses_official_registration_boundary():
    from verl.trainer.main_ppo_v0 import BaseTaskRunner

    from alphahebe.integrations.apollo.on_policy.task_runner import NativeTaskRunner

    runner = NativeTaskRunner()
    assert isinstance(runner, BaseTaskRunner)
    assert runner.role_worker_mapping == {}
    assert runner.mapping == {}

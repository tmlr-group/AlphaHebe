"""Canonical native task runner extends the pinned verl task runner."""

from importlib.util import find_spec

import pytest

if find_spec("alphaapollo") is None:
    pytest.skip("Optional integration requires alphaapollo", allow_module_level=True)

if find_spec("verl") is None:
    pytest.skip(
        "Optional native training requires pinned verl (Python 3.10-3.12)",
        allow_module_level=True,
    )


def test_apollo_task_runner_uses_official_registration_boundary():
    from verl.trainer.main_ppo_v0 import BaseTaskRunner

    from alphahebe.integrations.apollo.on_policy.task_runner import NativeTaskRunner

    runner = NativeTaskRunner()
    assert isinstance(runner, BaseTaskRunner)
    assert runner.role_worker_mapping == {}
    assert runner.mapping == {}

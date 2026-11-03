"""Legacy names resolve to the canonical provider objects, not copied classes."""

from importlib.util import find_spec

import pytest

if find_spec("alphaapollo") is None:
    pytest.skip("Optional integration requires alphaapollo", allow_module_level=True)
from alphacore.inference import huggingface as core

if find_spec("verl") is None:
    pytest.skip(
        "Optional native training requires pinned verl (Python 3.10-3.12)",
        allow_module_level=True,
    )

from alphahebe.integrations.apollo.on_policy import task_runner, trainer
from alphahebe.integrations.verl import hf_rollout_worker, hf_task_runner


def test_legacy_training_class_and_helper_names_are_exact_owner_aliases():
    assert task_runner.AlphaApolloTaskRunner is task_runner.NativeTaskRunner
    assert trainer.AlphaApolloRayPPOTrainer is trainer.NativeRayPPOTrainer
    assert hf_task_runner.AlphaApolloHFTaskRunner is hf_task_runner.HFTaskRunner
    assert hf_rollout_worker.AAHFRolloutWorker is hf_rollout_worker.HFRolloutWorker
    assert hf_rollout_worker._Req is core._Req
    assert hf_rollout_worker._first_eos_index is core._first_eos_index
    assert hf_rollout_worker._load_checked is core._load_checked

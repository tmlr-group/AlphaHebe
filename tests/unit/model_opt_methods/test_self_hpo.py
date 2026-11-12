"""First-round binding tests, not claims of model training or optimization gains."""

import subprocess
import sys
from dataclasses import replace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.model_opt_methods import resolve_model_method
from alphahebe.model_opt_methods.self_hpo import SelfHPOOptimizer
from alphahebe.search.model.sampling import SamplingPlan, TokenTurn, TrainingBatch, TrainingSample
from alphahebe.search.model.training import ModelTrainingRequest


@pytest.fixture
def binding(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"constructed model, not executable weights")
    (tmp_path / "tokenizer.json").write_text("{}")
    (tmp_path / "template.jinja").write_text("{{ messages }}")
    checkpoint = ModelCheckpoint.capture(
        tmp_path,
        format="constructed",
        tokenizer_files=("tokenizer.json",),
        template_files=("template.jinja",),
    )
    plan = SamplingPlan("round-1", checkpoint.policy, ("train-1", "train-2"), 2, 4, 0.9, 23)
    request = ModelTrainingRequest("grpo", checkpoint, plan, 1, 1e-6, 2, 128)
    return SelfHPOOptimizer(
        request,
        ModelHarnessConfig("hebe_local_model", config={"system_prompt": "choose"}),
        ("train-1",),
        ("system_prompt",),
        ("validation-1",),
        ("test-1",),
    )


def sampled_batch(binding, *, probabilities=(-0.5,)):
    plan = binding.request.sampling
    turn = TokenTurn((3,), (4,), (1,), probabilities)
    return TrainingBatch(
        plan,
        tuple(
            TrainingSample(
                plan.round_id, task, index, plan.policy, (turn,), float(index), bool(index)
            )
            for task in plan.task_ids
            for index in range(plan.group_size)
        ),
    )


def test_prepared_inputs_bind_policy_harness_tasks_and_request(binding):
    result = binding.prepare_inputs()
    assert result["status"] == "bound"
    assert result["method"] == "self_hpo"
    assert result["request_digest"] == binding.request.digest
    assert result["harness_digest"] == binding.harness.digest
    assert result["search_task_ids"] == ["train-1"]
    result["harness"]["config"]["system_prompt"] = "changed"
    assert binding.harness.config["system_prompt"] == "choose"


@pytest.mark.parametrize(
    "settings,message",
    [
        ({"search_task_ids": ("outside",)}, "subset"),
        ({"search_task_ids": ()}, "nonempty"),
        ({"search_task_ids": ("train-1", "train-1")}, "duplicates"),
        ({"validation_task_ids": ("train-2",)}, "disjoint"),
        ({"test_task_ids": ("validation-1",)}, "disjoint"),
        ({"mutable_fields": ()}, "nonempty"),
        ({"mutable_fields": ("checkpoint",)}, "existing harness"),
        ({"mutable_fields": "system_prompt"}, "sequence"),
    ],
)
def test_invalid_inputs_rejected_before_execution(binding, settings, message):
    with pytest.raises(ValueError, match=message):
        replace(binding, **settings)


def test_checkpoint_drift_is_rejected_on_every_binding_use(binding):
    from pathlib import Path

    Path(binding.request.checkpoint.directory, "weights.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="durable manifest"):
        binding.prepare_inputs()
    with pytest.raises(ValueError, match="durable manifest"):
        binding.verify_sampling(sampled_batch(binding), harness_digest=binding.harness.digest)


def test_sampling_verification_accepts_complete_bound_groups(binding):
    report = binding.verify_sampling(sampled_batch(binding), harness_digest=binding.harness.digest)
    assert report["status"] == "sampling_verified"
    assert report["samples"] == 4
    assert report["turns"] == report["response_tokens"] == 4


def test_sampling_rejects_changed_harness_and_sampling_settings(binding):
    batch = sampled_batch(binding)
    with pytest.raises(ValueError, match="harness differs"):
        binding.verify_sampling(batch, harness_digest="other")
    other = TrainingBatch(replace(batch.plan, temperature=1.1), batch.samples)
    with pytest.raises(ValueError, match="sampling plan differs"):
        binding.verify_sampling(other, harness_digest=binding.harness.digest)


def test_text_only_or_missing_logprob_capture_is_not_training_evidence(binding):
    with pytest.raises(TypeError, match="native TrainingBatch"):
        binding.verify_sampling("answer", harness_digest=binding.harness.digest)
    with pytest.raises(ValueError, match="native behavior log probabilities"):
        binding.verify_sampling(
            sampled_batch(binding, probabilities=None), harness_digest=binding.harness.digest
        )


def test_self_hpo_resolves_the_actual_model_artifact(binding):
    payload = binding.request.checkpoint.to_payload()
    resolved = resolve_model_method(
        "self_hpo", artifact_kind=payload.artifact_kind, media_type=payload.media_type
    )
    assert resolved is SelfHPOOptimizer
    assert resolved.__module__ == "alphahebe.model_opt_methods.self_hpo.optimizer"


@pytest.mark.parametrize(
    "name,kind,media,message",
    [
        ("unknown", "model", "application/json", "unknown model method"),
        ("self_hpo", "source", "application/json", "artifact kind"),
        ("self_hpo", "model", "text/plain", "media type"),
    ],
)
def test_model_method_rejects_unsupported_inputs_before_import(
    monkeypatch, name, kind, media, message
):
    import builtins

    original = builtins.__import__

    def guarded_import(module, *args, **kwargs):
        if module.startswith("alphahebe.model_opt_methods.self_hpo"):
            raise AssertionError("unsupported input imported the method")
        return original(module, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ValueError, match=message):
        resolve_model_method(name, artifact_kind=kind, media_type=media)


def test_cold_resolution_does_not_import_optional_providers_or_training_engines():
    code = """
import importlib.abc
import sys

class Forbid(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'ray', 'verl', 'alphadiana', 'alphaapollo'}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, Forbid())
from alphahebe.model_opt_methods import resolve_model_method
method = resolve_model_method('self_hpo', artifact_kind='model', media_type='application/json')
assert method.__name__ == 'SelfHPOOptimizer'
assert method.__module__ == 'alphahebe.model_opt_methods.self_hpo.optimizer'
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr

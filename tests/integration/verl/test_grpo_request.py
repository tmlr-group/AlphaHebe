"""Invalid requests fail before importing distributed training dependencies."""

from dataclasses import asdict

import pytest

from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.backends.verl.on_policy.grpo import run_request
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


def request():
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 4, 1.0, 0
    )
    return {
        "checkpoint": {},
        "sampling_plan": asdict(plan),
        "training_envelope": {"configuration": {}},
        "output_dir": "/unwritten",
        "total_steps": 2,
        "learning_rate": 0.001,
        "micro_batch_size": 2,
        "max_prompt_tokens": 64,
    }


@pytest.mark.parametrize("field", ["total_steps", "micro_batch_size", "max_prompt_tokens"])
@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_invalid_integer_settings_fail_before_runtime(field, value):
    with pytest.raises(ValueError, match=field):
        run_request({**request(), field: value})


@pytest.mark.parametrize("value", [True, 0, -1, float("inf"), float("nan")])
def test_invalid_learning_rate_fails_before_runtime(value):
    with pytest.raises(ValueError, match="learning_rate"):
        run_request({**request(), "learning_rate": value})


def test_unknown_training_settings_are_not_ignored():
    with pytest.raises(ValueError, match="fields"):
        run_request({**request(), "allow_stale": True})


def test_singleton_group_rejected():
    data = request()
    data["sampling_plan"]["group_size"] = 1
    with pytest.raises(ValueError, match="at least two"):
        run_request(data)


@pytest.mark.parametrize(
    "harness", [{}, {"name": "arbitrary"}, {"name": "hebe_opencode", "version": "2"}]
)
def test_invalid_live_harness_is_not_ignored(harness):
    with pytest.raises((TypeError, ValueError)):
        run_request({**request(), "harness": harness})


def test_implicit_padding_is_not_used_to_complete_groups():
    with pytest.raises(ValueError, match="microbatch"):
        run_request({**request(), "micro_batch_size": 3})


def test_native_composition_aligns_multiturn_precision_before_launch(tmp_path, monkeypatch):
    import json
    import os

    model = os.environ.get("ALPHAHEBE_TEST_MODEL")
    if model is None:
        pytest.skip("requires the pinned native runtime and a cached model")
    ray = pytest.importorskip("ray")
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    checkpoint = capture_checkpoint(model)
    value = request()
    value["checkpoint"] = asdict(checkpoint)
    value["sampling_plan"]["policy"] = asdict(checkpoint.policy)
    value["training_envelope"] = {
        "configuration": {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "task", "problem": "Q", "answer": "A"}]},
        }
    }
    value["output_dir"] = str(tmp_path / "native")
    value["harness"] = {"name": "hebe_opencode"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(ray, "is_initialized", lambda: False)

    class BeforeLaunch(Exception):
        pass

    def stop(**kwargs):
        assert kwargs["runtime_env"]["env_vars"]["VLLM_ATTENTION_BACKEND"] == "FLEX_ATTENTION"
        raise BeforeLaunch

    monkeypatch.setattr(ray, "init", stop)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    with pytest.raises(BeforeLaunch):
        run_request(value)
    config = OmegaConf.load(tmp_path / "native" / "resolved-config.yaml")
    assert config.actor_rollout_ref.rollout.dtype == "float32"
    assert config.actor_rollout_ref.rollout.enable_prefix_caching is False
    assert config.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "fp32"
    assert config.actor_rollout_ref.model.override_config.attn_implementation == "sdpa"
    assert config.actor_rollout_ref.model.enable_gradient_checkpointing is True
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == value["micro_batch_size"]
    recorded = json.loads((tmp_path / "native" / "ray-runtime.json").read_text())
    assert recorded["runtime_env"]["env_vars"]["VLLM_ATTENTION_BACKEND"] == "FLEX_ATTENTION"


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("harness_name", ["hebe_pi", "hebe_deepseek"])
def test_native_two_gpu_composition_before_launch(tmp_path, monkeypatch, dtype, harness_name):
    import os
    import sys

    model = os.environ.get("ALPHAHEBE_TEST_MODEL")
    if model is None:
        pytest.skip("requires the pinned native runtime and a cached model")
    ray = pytest.importorskip("ray")
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    checkpoint = capture_checkpoint(model)
    value = request()
    value["checkpoint"] = asdict(checkpoint)
    value["sampling_plan"]["policy"] = asdict(checkpoint.policy)
    value["training_envelope"] = {
        "configuration": {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "task", "problem": "Q", "answer": "A"}]},
        }
    }
    value["output_dir"] = str(tmp_path / "native")
    value["micro_batch_size"] = 1
    value["lora"] = [8, 16] if dtype == "bfloat16" else None
    value["harness"] = {
        "name": harness_name,
        "config": {
            "image": "sha256:" + "0" * 64,
            "inference_python": sys.executable,
            "vllm_version": "0.19.1",
            "tool_call_parser": "qwen3_coder",
            "inference_dtype": dtype,
            "tensor_parallel_size": 2,
            "max_model_len": 128,
        },
    }
    if dtype == "bfloat16":
        value["harness"]["config"]["gdn_prefill_backend"] = "triton"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    monkeypatch.setattr(ray, "is_initialized", lambda: False)

    class BeforeLaunch(Exception):
        pass

    def stop(**kwargs):
        assert kwargs["num_gpus"] == 2
        if dtype == "float32":
            assert kwargs["runtime_env"]["env_vars"]["VLLM_ATTENTION_BACKEND"] == "FLEX_ATTENTION"
            assert kwargs["runtime_env"]["env_vars"]["NVIDIA_TF32_OVERRIDE"] == "0"
        else:
            assert "VLLM_ATTENTION_BACKEND" not in kwargs["runtime_env"]["env_vars"]
        raise BeforeLaunch

    monkeypatch.setattr(ray, "init", stop)
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    if dtype == "float32":
        with pytest.raises(ValueError, match="FP32 native GRPO requires full-parameter"):
            run_request({**value, "lora": [8, 16]})
    with pytest.raises(BeforeLaunch):
        run_request(value)
    config = OmegaConf.load(tmp_path / "native" / "resolved-config.yaml")
    assert config.trainer.n_gpus_per_node == 2
    assert config.actor_rollout_ref.model.lora_rank == (8 if dtype == "bfloat16" else 0)
    assert config.actor_rollout_ref.model.lora_alpha == 16
    assert config.actor_rollout_ref.actor.ppo_mini_batch_size == 2
    assert config.actor_rollout_ref.rollout.tensor_model_parallel_size == 2
    assert config.actor_rollout_ref.rollout.dtype == dtype
    assert config.actor_rollout_ref.actor.fsdp_config.model_dtype == "float32"
    if dtype == "float32":
        assert config.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "fp32"
        assert config.actor_rollout_ref.model.override_config.attn_implementation == "sdpa"
        assert (
            config.actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend
            == "FLEX_ATTENTION"
        )
    assert config.actor_rollout_ref.actor.fsdp_config.param_offload is True
    assert list(config.actor_rollout_ref.actor.checkpoint.save_contents) == ["hf_model"]
    if dtype == "bfloat16":
        assert config.actor_rollout_ref.actor.strategy == "fsdp2"
        assert config.actor_rollout_ref.actor.fsdp_config.offload_policy is True
        assert config.actor_rollout_ref.rollout.load_format == "safetensors"
        assert config.actor_rollout_ref.rollout.layered_summon is True
        assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config == {
            "gdn_prefill_backend": "triton"
        }
    else:
        assert config.actor_rollout_ref.rollout.load_format == "dummy"


def test_live_collector_keeps_declared_harness_imports(tmp_path):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    from alphahebe.backends.verl.rollouts.diana_collector import DianaCollector
    from alphahebe.integrations.diana.models.config import ModelHarnessConfig
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    envelope = EvaluationEnvelope({"benchmark_name": "fixture", "scorer_name": "exact_match"})
    harness = ModelHarnessConfig("hebe_opencode", imports=("declared_plugin",))
    collector = DianaCollector(
        checkpoint=None,
        plan=None,
        envelope=envelope,
        output=tmp_path,
        tokenizer=None,
        prompt_length=32,
        harness=harness,
    )
    assert collector.envelope.imports == harness.envelope(envelope).imports
    assert "declared_plugin" in collector.envelope.imports


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_qwen_gdn_profile_selects_matching_actor_and_decode_worker(tmp_path, monkeypatch, dtype):
    import json
    import sys

    ray = pytest.importorskip("ray")
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from omegaconf import OmegaConf

    from alphahebe.integrations.bindings.huggingface import capture_checkpoint

    model = tmp_path / "model"
    config = transformers.Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 1,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [3, 3, 2],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "out_hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 1,
        },
    )
    transformers.Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).save_pretrained(model)
    (model / "tokenizer_config.json").write_text(json.dumps({"chat_template": "{{ messages }}"}))
    checkpoint = capture_checkpoint(model)
    value = request()
    value.update(checkpoint=asdict(checkpoint), output_dir=str(tmp_path / "native"), lora=[8, 16])
    value["micro_batch_size"] = 1
    value["sampling_plan"]["policy"] = asdict(checkpoint.policy)
    value["training_envelope"] = {
        "configuration": {
            "benchmark_name": "custom",
            "scorer_name": "exact_match",
            "benchmark_config": {"problems": [{"id": "task", "problem": "Q", "answer": "A"}]},
        }
    }
    value["harness"] = {
        "name": "hebe_pi",
        "config": {
            "image": "sha256:" + "0" * 64,
            "inference_python": sys.executable,
            "vllm_version": "0.24.0",
            "tensor_parallel_size": 2,
            "max_model_len": 128,
        },
    }
    if dtype == "float32":
        value["harness"]["config"].update(
            inference_dtype=dtype,
            gdn_prefill_backend="torch",
            inference_offload={"group_size": 2, "num_in_group": 1, "prefetch_step": 1},
            prefill_token_budget=64,
        )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    monkeypatch.setattr(ray, "shutdown", lambda: None)

    class BeforeLaunch(Exception):
        pass

    def stop(**kwargs):
        expected = "hebe_qwen_fp32" if dtype == "float32" else "hebe_qwen_gdn"
        assert kwargs["runtime_env"]["env_vars"]["VERL_ENGINE_VENDOR"] == expected
        assert kwargs["runtime_env"]["worker_process_setup_hook"] == (
            "alphahebe.backends.verl.on_policy.grpo.prepare_qwen_worker"
        )
        raise BeforeLaunch

    monkeypatch.setattr(ray, "init", stop)
    with pytest.raises(BeforeLaunch):
        run_request(value)
    resolved = OmegaConf.load(tmp_path / "native/resolved-config.yaml")
    assert (
        resolved.actor_rollout_ref.model.external_lib == "alphahebe.backends.verl.engines.qwen_gdn"
    )
    worker = resolved.actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls
    if dtype == "float32":
        assert worker == "alphahebe.integrations.diana.serving.fp32_gdn.FP32GDNWorker"
        assert resolved.actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype == "fp32"
        assert resolved.actor_rollout_ref.rollout.engine_kwargs.vllm.offload_backend == "prefetch"
        assert resolved.actor_rollout_ref.rollout.max_num_batched_tokens == 64
        assert resolved.actor_rollout_ref.rollout.enable_chunked_prefill
    else:
        assert worker == "alphahebe.integrations.diana.serving.gdn_precision.GDNPrecisionWorker"
    assert resolved.actor_rollout_ref.actor.fsdp_config.offload_policy is True
    assert resolved.alphahebe.get("max_rollout_logprob_error", 0.05) == 0.05


def test_lora_step_reuses_its_publication_without_a_second_weight_scan(tmp_path, monkeypatch):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    import json
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.backends.verl.on_policy import grpo_runner

    baseline = tmp_path / "baseline"
    baseline.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (baseline / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        baseline, format="hf", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    trainer = object.__new__(grpo_runner.DianaGRPOTrainer)
    trainer.config = OmegaConf.create({"alphahebe": {"lora": [8, 16]}})
    trainer.global_steps = 1
    trainer.traj_collector = SimpleNamespace(output=tmp_path / "native", checkpoint=checkpoint)
    publications = []

    def publish(*args, **kwargs):
        publications.append((args, kwargs))
        return checkpoint

    def forbidden(*args, **kwargs):
        pytest.fail("LoRA step reread its already published weights")

    monkeypatch.setattr(grpo_runner.StepwisePPOTrainer, "_save_checkpoint", lambda self: None)
    monkeypatch.setattr(grpo_runner, "publish_lora_checkpoint", publish)
    monkeypatch.setattr(grpo_runner, "capture_checkpoint", forbidden)
    monkeypatch.setattr(ModelCheckpoint, "verify", forbidden)
    trainer._save_checkpoint()
    assert len(publications) == 1
    saved = json.loads((tmp_path / "native/models/step-1.json").read_text())
    assert saved == json.loads(json.dumps(asdict(checkpoint)))


def test_live_collector_dispatches_json_benchmark_configuration(tmp_path, monkeypatch):
    pytest.importorskip("ray")
    pytest.importorskip("verl")
    from types import SimpleNamespace
    from unittest.mock import Mock

    from alphahebe.backends.verl.rollouts import diana_collector as module
    from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
    from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope

    configuration = {
        "benchmark_name": "evox_problems",
        "scorer_name": "evox_problems",
        "benchmark_config": {"problems": [{"id": "circle", "path": "math/circle"}]},
        "scorer_config": {"nested": {"thresholds": [0.1, 0.2]}},
    }
    envelope = EvaluationEnvelope(configuration)
    before = canonical_bytes(envelope.configuration)
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("evox_circle",), 2, 4, 1.0, 0
    )
    collector = module.DianaCollector(
        checkpoint=SimpleNamespace(
            resolve_directory=Mock(),
            verify=Mock(side_effect=AssertionError("sampling must not rehash weights")),
            policy=plan.policy,
        ),
        plan=plan,
        envelope=envelope,
        output=tmp_path,
        tokenizer=None,
        prompt_length=32,
    )
    collector.trainer = SimpleNamespace(
        global_steps=1, rollout_publication=SimpleNamespace(weights_version="step-1-sync-test")
    )
    collector.client = object()
    monkeypatch.setattr(module, "implementation_identity", lambda: {})
    monkeypatch.setattr(module, "plugin_identity", lambda imports: {})

    class Dispatched(Exception):
        pass

    def dispatch(*args):
        request = args[5]
        assert request["runtime"] == module.verify_runtime(mode=envelope.provenance_mode)
        assert request["provenance_mode"] == envelope.provenance_mode
        assert request["agent"]["config"] == {"sampling_plan": asdict(args[2])}
        evaluation = request["evaluation"]
        assert evaluation == {**configuration, "num_samples": 2}
        problems = evaluation["benchmark_config"]["problems"]
        assert type(problems) is list
        assert type(problems[0]) is dict
        assert type(evaluation["scorer_config"]["nested"]["thresholds"]) is list
        problems[0]["id"] = "worker-local-change"
        assert canonical_bytes(envelope.configuration) == before
        raise Dispatched

    monkeypatch.setattr(
        module.ray, "remote", lambda **kwargs: lambda fn: SimpleNamespace(remote=dispatch)
    )
    batch = SimpleNamespace(non_tensor_batch={"task_id": ["evox_circle"], "uid": ["group"]})
    with pytest.raises(Dispatched):
        collector.multi_turn_loop(batch, None, True)

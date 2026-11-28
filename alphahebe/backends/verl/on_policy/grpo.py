"""Isolated native GRPO job; model updates stay in verl, sampling stays in Diana."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from alphahebe._internal.cuda_devices import cuda_devices
from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.backends.verl.runtime.provenance import preflight_training, verify_runtime
from alphahebe.integrations.bindings.huggingface import resolve_checkpoint, validate_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.opd.config import OPDConfig
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig


def prepare_qwen_worker():
    """Register the actor engine in each Ray process before config deserialization."""
    from importlib import import_module

    import_module("alphahebe.backends.verl.engines.qwen_gdn")


def run_request(request, *, distributed=None):
    optional = {
        "harness",
        "lora",
        "max_rollout_logprob_error",
        "replay_rollout_routes",
        "algorithm",
        "codapo",
        "rewardflow",
        "opd",
    }
    if set(request) - optional != {
        "checkpoint",
        "sampling_plan",
        "training_envelope",
        "output_dir",
        "total_steps",
        "learning_rate",
        "micro_batch_size",
        "max_prompt_tokens",
    }:
        raise ValueError("GRPO request fields differ from the supported contract")
    algorithm = request.get("algorithm", "grpo")
    if algorithm not in {"grpo", "codapo", "rewardflow", "opd"}:
        raise ValueError("unsupported native on-policy algorithm")
    for method in ("codapo", "rewardflow", "opd"):
        if (method in request) != (algorithm == method):
            raise ValueError(f"{method} requires its explicit native configuration")
    if algorithm == "codapo":
        CoDaPOConfig(**request["codapo"])
    if algorithm == "rewardflow":
        RewardFlowConfig(**request["rewardflow"])
    opd = OPDConfig.from_dict(request["opd"]) if algorithm == "opd" else None
    tolerance = request.get("max_rollout_logprob_error", 0.05)
    replay_routes = request.get("replay_rollout_routes", False)
    if type(replay_routes) is not bool:
        raise ValueError("replay_rollout_routes must be boolean")
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("max_rollout_logprob_error must be positive and finite")
    harness = (
        ModelHarnessConfig(**request["harness"]) if request.get("harness") is not None else None
    )
    if harness is not None and (
        harness.version != "1"
        or (
            algorithm != "rewardflow"
            and harness.name
            not in {
                "hebe_opencode",
                "hebe_pi",
                "hebe_deepseek",
            }
        )
    ):
        raise ValueError("GRPO requires an explicit supported live-token harness")
    lora = request.get("lora")
    if lora is not None and (
        not isinstance(lora, list | tuple)
        or len(lora) != 2
        or any(type(value) is not int or value < 1 for value in lora)
    ):
        raise ValueError("lora must contain a positive rank and alpha")
    for name in ("total_steps", "micro_batch_size", "max_prompt_tokens"):
        if type(request[name]) is not int or request[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if algorithm == "codapo" and request["total_steps"] % 2:
        raise ValueError("CoDaPO requires complete pairs of optimizer steps")
    lr = request["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be positive and finite")
    plan = dict(request["sampling_plan"])
    plan["policy"] = PolicyIdentity(**plan["policy"])
    plan = SamplingPlan(**plan)
    if plan.group_size < 2:
        raise ValueError("GRPO requires at least two samples per task")
    trajectories = len(plan.task_ids) * plan.group_size
    if trajectories % request["micro_batch_size"]:
        raise ValueError("complete GRPO groups must divide the actor microbatch size")
    envelope = EvaluationEnvelope(**request["training_envelope"])
    if envelope.credential_env:
        raise ValueError("live training sampling does not accept evaluator credential injection")
    checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
    if checkpoint.policy != plan.policy:
        raise ValueError("initial GRPO plan does not match the base policy")
    model_path = resolve_checkpoint(checkpoint)
    teacher_path = None
    if opd is not None:
        if lora is not None or replay_routes:
            raise ValueError(
                "native colocated OPD requires full-parameter training without route replay"
            )
        opd.validate_student(checkpoint)
        teacher_path = validate_checkpoint(opd.teacher)
    if algorithm not in {"grpo", "codapo"} and replay_routes:
        raise ValueError("rollout router replay only applies to GRPO")
    output = Path(request["output_dir"])
    if (
        not output.is_absolute()
        or output.exists()
        or output.resolve().is_relative_to(model_path.resolve())
    ):
        raise ValueError("GRPO output must be a new absolute directory outside the baseline")
    if teacher_path is not None and output.resolve().is_relative_to(teacher_path.resolve()):
        raise ValueError("OPD output must be outside the teacher checkpoint")
    if distributed is not None:
        from alphahebe.backends.verl.runtime.distributed import DistributedTraining

        if not isinstance(distributed, DistributedTraining):
            raise TypeError("distributed must be a DistributedTraining topology")
        distributed.validate_algorithm(algorithm)
        distributed.validate_path(model_path)
        distributed.validate_path(output)
    runtime = verify_runtime()
    preflight_training(algorithm, lora=lora is not None)

    import ray
    import torch
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl.trainer.main_ppo import run_ppo

    from alphahebe.backends.verl.on_policy.grpo_runner import DianaTaskRunner

    if ray.is_initialized():
        raise RuntimeError("training must own its isolated Ray cluster")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_count = torch.cuda.device_count()
    if gpu_count != len(cuda_devices(visible)):
        raise RuntimeError("GRPO requires an explicit, unique, available CUDA device selection")
    if distributed is not None and gpu_count != distributed.gpus_per_node:
        raise ValueError("driver GPU binding does not match the distributed topology")
    global_gpu_count = distributed.world_size if distributed is not None else gpu_count
    global_micro_batch = request["micro_batch_size"] * global_gpu_count
    if harness is None and trajectories % global_micro_batch:
        raise ValueError("complete GRPO groups must divide global actor microbatches")
    native_settings = None
    if (
        algorithm == "rewardflow"
        and harness is not None
        and harness.name
        in {
            "hebe_pi",
            "hebe_deepseek",
            "hebe_opencode",
        }
    ):
        raise ValueError("RewardFlow tool training requires a Diana state-transition adapter")
    if harness is not None and harness.name in {"hebe_pi", "hebe_deepseek"}:
        from alphahebe.integrations.diana._internal.native_config import checkpoint_settings
        from alphahebe.integrations.diana.training.rollout import capture_runtime_types

        native_settings = checkpoint_settings(harness.config)
        fp32_lora = (
            native_settings.get("vllm_version") == "0.24.0"
            and native_settings.get("gdn_prefill_backend") == "torch"
        )
        if (
            lora is not None
            and native_settings.get("inference_dtype") == "float32"
            and not fp32_lora
        ):
            raise ValueError(
                "FP32 native GRPO requires full-parameter training; "
                "the supported vLLM LoRA kernels require FP16/BF16"
            )
        capture_runtime_types(
            native_settings.get("vllm_version", "0.12.0"),
            native_settings.get("tool_call_parser", "hermes"),
        )
        parallel_size = native_settings.get("tensor_parallel_size", 1)
        if gpu_count % parallel_size:
            raise ValueError("Native tensor_parallel_size must divide the visible GPU count")
        if native_settings["max_model_len"] < request["max_prompt_tokens"] + plan.max_new_tokens:
            raise ValueError("Native context limit is smaller than the training sequence bound")
    with initialize_config_module(
        config_module="alphahebe.backends.verl.configs", version_base=None
    ):
        config = compose(config_name="grpo")
    overrides = {
        "alphahebe": request,
        "actor_rollout_ref.model.path": str(model_path),
        "actor_rollout_ref.model.trust_remote_code": False,
        "actor_rollout_ref.model.use_remove_padding": False,
        "actor_rollout_ref.model.enable_gradient_checkpointing": lora is not None,
        "actor_rollout_ref.model.lora_rank": lora[0] if lora else 0,
        "actor_rollout_ref.model.lora_alpha": lora[1] if lora else 16,
        # Variable turn counts must not create synthetic rows. One microbatch
        # per native optimizer minibatch; the collector rejects nondivisible rows.
        "actor_rollout_ref.actor.ppo_mini_batch_size": global_micro_batch
        if harness
        else trajectories,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": request["micro_batch_size"],
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.optim.lr": lr,
        "actor_rollout_ref.actor.optim.weight_decay": 0.0,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile": False,
        # Run resumption is not supported; retain the native HF export needed
        # for versioned weight publication, not duplicate FSDP/optimizer shards.
        "actor_rollout_ref.actor.checkpoint.save_contents": ["hf_model"],
        "actor_rollout_ref.rollout.name": "vllm",
        "actor_rollout_ref.rollout.n": 1,
        "actor_rollout_ref.rollout.agent.num_workers": 1,
        "actor_rollout_ref.rollout.temperature": plan.temperature,
        "actor_rollout_ref.rollout.top_p": 1.0,
        "actor_rollout_ref.rollout.top_k": -1,
        "actor_rollout_ref.rollout.logprobs_mode": "processed_logprobs",
        "actor_rollout_ref.rollout.calculate_log_probs": True,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": request["micro_batch_size"],
        "actor_rollout_ref.rollout.gpu_memory_utilization": 0.1,
        "actor_rollout_ref.rollout.enforce_eager": True,
        "actor_rollout_ref.rollout.enable_chunked_prefill": False,
        "actor_rollout_ref.rollout.max_model_len": request["max_prompt_tokens"]
        + plan.max_new_tokens,
        "actor_rollout_ref.rollout.max_num_batched_tokens": max(
            128, request["max_prompt_tokens"] + plan.max_new_tokens
        ),
        "actor_rollout_ref.rollout.max_num_seqs": trajectories,
        "actor_rollout_ref.rollout.checkpoint_engine.backend": "naive",
        "data.train_files": None,
        "data.val_files": None,
        "data.train_batch_size": len(plan.task_ids),
        "data.val_batch_size": len(plan.task_ids),
        "data.max_prompt_length": request["max_prompt_tokens"],
        "data.max_response_length": plan.max_new_tokens,
        "data.dataloader_num_workers": 0,
        "algorithm.adv_estimator": "codapo" if algorithm == "codapo" else "grpo",
        "algorithm.use_kl_in_reward": False,
        "reward.reward_model.enable": False,
        "reward.num_workers": 1,
        "trainer.n_gpus_per_node": gpu_count,
        "trainer.nnodes": len(distributed.nodes) if distributed is not None else 1,
        "trainer.total_training_steps": request["total_steps"],
        "trainer.total_epochs": request["total_steps"],
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.default_hdfs_dir": None,
        "trainer.resume_mode": "disable",
        "trainer.val_before_train": False,
        "trainer.test_freq": -1,
        "trainer.save_freq": 1,
        "trainer.logger": ["console", "file"],
        "trainer.project_name": "alphahebe-model-learning",
        "trainer.experiment_name": algorithm,
        "trainer.balance_batch": False,
    }
    if algorithm == "codapo":
        overrides["data.shuffle"] = False
        overrides["trainer.total_epochs"] = request["total_steps"] // 2
    if harness is not None and harness.name == "hebe_opencode":
        # Long tool contexts amplify reduced-precision inference/training
        # differences. Keep the first live adapter in FP32 and retain the strict
        # likelihood gate; throughput tuning needs separate parity evidence.
        overrides["actor_rollout_ref.rollout.dtype"] = "float32"
        overrides["actor_rollout_ref.rollout.gpu_memory_utilization"] = 0.2
        overrides["actor_rollout_ref.rollout.enable_prefix_caching"] = False
        overrides["actor_rollout_ref.model.enable_gradient_checkpointing"] = True
        overrides["actor_rollout_ref.model.override_config"] = {"attn_implementation": "sdpa"}
        overrides["actor_rollout_ref.actor.fsdp_config.mixed_precision"] = {
            "param_dtype": "fp32",
            "reduce_dtype": "fp32",
            "buffer_dtype": "fp32",
        }
    if native_settings is not None:
        from alphahebe.integrations.diana._internal.native_config import vllm_resource_options

        # Native harnesses use an explicitly selected inference profile. Old-policy
        # likelihood validation remains mandatory, including after weight sync.
        overrides["actor_rollout_ref.rollout.tensor_model_parallel_size"] = native_settings.get(
            "tensor_parallel_size", 1
        )
        overrides["actor_rollout_ref.rollout.gpu_memory_utilization"] = native_settings[
            "gpu_memory_utilization"
        ]
        overrides["actor_rollout_ref.rollout.enable_prefix_caching"] = False
        dtype = native_settings.get("inference_dtype", "bfloat16")
        overrides["actor_rollout_ref.rollout.dtype"] = dtype
        overrides["actor_rollout_ref.model.enable_gradient_checkpointing"] = True
        # Keep initialization in FP32 even for BF16 rollout/computation: casting
        # the whole model earlier irreversibly rounds Qwen's RoPE buffers.
        overrides["actor_rollout_ref.actor.fsdp_config.model_dtype"] = "float32"
        if dtype == "float32":
            overrides["actor_rollout_ref.model.override_config"] = {"attn_implementation": "sdpa"}
            if native_settings.get("vllm_version", "0.12.0") != "0.12.0":
                overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend"] = (
                    "FLEX_ATTENTION"
                )
            overrides["actor_rollout_ref.actor.fsdp_config.mixed_precision"] = {
                "param_dtype": "fp32",
                "reduce_dtype": "fp32",
                "buffer_dtype": "fp32",
            }
        # verl builds the actor before starting its vLLM engine. Offload the
        # actor after FSDP initialization and between train/eval contexts so
        # its sharded weights do not overlap the full rollout replica on GPU.
        overrides["actor_rollout_ref.actor.fsdp_config.param_offload"] = True
        if lora is not None:
            # FP32 model shards and a colocated rollout cannot fit together on
            # two 80 GB GPUs during the first adapter sync. FSDP2's CPU offload
            # policy keeps the authoritative FP32 shards off GPU, while its
            # layered adapter gather transfers only the small trainable LoRA
            # tensors. This preserves the model/RoPE precision contract.
            overrides["actor_rollout_ref.actor.strategy"] = "fsdp2"
            overrides["actor_rollout_ref.actor.fsdp_config.offload_policy"] = True
            # Load the verified baseline directly in vLLM and synchronize only
            # the adapter. Dummy loading would trigger a full-model base sync;
            # a full FSDP summon overlaps vLLM's weights and exceeds 80 GB.
            overrides["actor_rollout_ref.rollout.load_format"] = "safetensors"
            overrides["actor_rollout_ref.rollout.layered_summon"] = True
        if native_settings.get("gdn_prefill_backend") == "torch":
            overrides["actor_rollout_ref.actor.strategy"] = "fsdp2"
            overrides["actor_rollout_ref.actor.fsdp_config.offload_policy"] = True
            overrides["actor_rollout_ref.actor.fsdp_config.optimizer_offload"] = True
            overrides["actor_rollout_ref.rollout.load_format"] = "safetensors"
            overrides["actor_rollout_ref.rollout.layered_summon"] = True
            overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls"] = (
                "alphahebe.integrations.diana.serving.fp32_gdn.FP32GDNWorker"
            )
            overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.block_size"] = 512
            overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt"] = {
                "image": 0,
                "video": 0,
            }
            overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config"] = {
                "gdn_prefill_backend": "triton"
            }
        elif "gdn_prefill_backend" in native_settings:
            overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config"] = {
                "gdn_prefill_backend": native_settings["gdn_prefill_backend"]
            }
        for key, value in vllm_resource_options(native_settings).items():
            prefix = "actor_rollout_ref.rollout."
            if key not in {"max_num_batched_tokens", "enable_chunked_prefill"}:
                prefix += "engine_kwargs.vllm."
            overrides[prefix + key] = value
    if replay_routes:
        if (
            native_settings is None
            or native_settings.get("vllm_version") != "0.19.1"
            or native_settings.get("inference_dtype") != "float32"
            or native_settings.get("gdn_prefill_backend") != "torch"
            or lora is not None
        ):
            raise ValueError(
                "route replay requires native FP32 full-parameter Qwen, vLLM 0.19.1 and Torch GDN"
            )
        overrides.update(
            {
                "actor_rollout_ref.model.external_lib": (
                    "alphahebe.backends.verl.engines.replay_engine"
                ),
                "actor_rollout_ref.rollout.enable_rollout_routing_replay": True,
                "actor_rollout_ref.rollout.engine_kwargs.vllm.enable_return_routed_experts": True,
                "actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls": (
                    "alphahebe.integrations.diana.serving.route_capture.RouteCaptureWorker"
                ),
                "actor_rollout_ref.rollout.engine_kwargs.vllm.scheduler_cls": (
                    "alphahebe.integrations.diana.serving.route_capture.RouteCaptureScheduler"
                ),
            }
        )
    qwen_gdn_profile = (
        native_settings is not None
        and native_settings.get("vllm_version") == "0.24.0"
        and json.loads((model_path / "config.json").read_text()).get("model_type") == "qwen3_5"
    )
    qwen_gdn_precision = (
        qwen_gdn_profile and native_settings.get("inference_dtype", "bfloat16") == "bfloat16"
    )
    qwen_fp32_precision = qwen_gdn_profile and not qwen_gdn_precision
    if qwen_gdn_profile:
        if runtime["dependencies"]["transformers"] != "5.9.0":
            raise ValueError("The qualified Qwen GDN profile requires Transformers 5.9.0")
        overrides["actor_rollout_ref.model.external_lib"] = (
            "alphahebe.backends.verl.engines.qwen_gdn"
        )
    if qwen_fp32_precision and native_settings.get("gdn_prefill_backend") != "torch":
        raise ValueError("The FP32 Qwen profile requires the explicit Torch GDN backend")
    if qwen_gdn_precision:
        overrides["actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls"] = (
            "alphahebe.integrations.diana.serving.gdn_precision.GDNPrecisionWorker"
        )
    if opd is not None:
        from alphahebe.backends.verl.on_policy.opd import opd_overrides, validate_opd_tokenizers

        overrides.update(
            opd_overrides(
                opd,
                teacher_path,
                gpu_count,
                request["max_prompt_tokens"] + plan.max_new_tokens,
                overrides.get("actor_rollout_ref.rollout.tensor_model_parallel_size", 1),
            )
        )
    for key, value in overrides.items():
        OmegaConf.update(
            config,
            key,
            value,
            merge=False,
            force_add=key
            in {
                "alphahebe",
                "actor_rollout_ref.actor.fsdp_config.mixed_precision",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.block_size",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.limit_mm_per_prompt",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.enable_return_routed_experts",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.scheduler_cls",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.offload_backend",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.offload_group_size",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.offload_num_in_group",
                "actor_rollout_ref.rollout.engine_kwargs.vllm.offload_prefetch_step",
            },
        )
    OmegaConf.resolve(config)
    if opd is not None:
        from verl.utils.config import omega_conf_to_dataclass

        omega_conf_to_dataclass(config.distillation)
        validate_opd_tokenizers(model_path, teacher_path)
    output.mkdir(parents=True, mode=0o700)
    (output / "request.json").write_text(json.dumps(request, indent=2))
    (output / "resolved-config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    env = get_ppo_ray_runtime_env()
    if distributed is not None:
        env.setdefault("env_vars", {}).update(distributed.communication_env)
    env.setdefault("env_vars", {})["VERL_FILE_LOGGER_PATH"] = str(output / "native-metrics.jsonl")
    if replay_routes:
        env["env_vars"]["VERL_ENGINE_VENDOR"] = "hebe_r3"
        env["env_vars"]["HEBE_ROUTE_AUDIT_DIR"] = str(output / "route-replay-audit")
    if qwen_gdn_profile:
        env["env_vars"]["VERL_ENGINE_VENDOR"] = (
            "hebe_qwen_gdn" if qwen_gdn_precision else "hebe_qwen_fp32"
        )
        # HFModelConfig imports external_lib only in __post_init__. Ray unpickles
        # that config without running __post_init__, so each worker must register
        # the engine explicitly or verl silently selects its default vendor.
        env["worker_process_setup_hook"] = (
            "alphahebe.backends.verl.on_policy.grpo.prepare_qwen_worker"
        )
    if (harness is not None and harness.name == "hebe_opencode") or (
        native_settings is not None and native_settings.get("inference_dtype") == "float32"
    ):
        # FP32 alone is insufficient: vLLM's default Triton attention uses tl.dot
        # without IEEE input precision. FLEX honors torch's FP32 precision policy.
        # A retained long-context row differed by 0.140 with default attention vs
        # 0.00024 with FLEX. Keep the independent per-round likelihood gate too.
        env["env_vars"]["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
        env["env_vars"]["NVIDIA_TF32_OVERRIDE"] = "0"
        env["env_vars"]["TRITON_F32_DEFAULT"] = "ieee"
    # Ray's Unix socket names exceed AF_UNIX limits under long experiment paths.
    # Honor TMPDIR so the caller can select a short path with adequate space.
    ray_directory = tempfile.mkdtemp(prefix="hebe-ray-") if distributed is None else None
    (output / "ray-runtime.json").write_text(
        json.dumps(
            {
                "directory": ray_directory,
                "runtime_env": env,
                **({"address": distributed.ray_address} if distributed is not None else {}),
            },
            indent=2,
        )
    )
    try:
        # address='local' must never attach this job to an existing user cluster.
        if distributed is None:
            ray.init(
                address="local",
                # Three CPUs per pinned verl GPU bundle, plus driver and Diana sampler.
                num_cpus=max(8, 3 * gpu_count + 2),
                num_gpus=gpu_count,
                include_dashboard=False,
                object_store_memory=256 * 1024 * 1024,
                _temp_dir=ray_directory,
                runtime_env=env,
            )
        else:
            from uuid import uuid4

            from alphahebe.backends.verl.runtime.distributed import attest_ray_workers

            ray.init(
                address=distributed.ray_address,
                namespace="hebe-" + uuid4().hex,
                runtime_env=env,
            )
            runtime["distributed"] = attest_ray_workers(
                ray, distributed, checkpoint, output, runtime.copy()
            )
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(DianaTaskRunner))
    finally:
        ray.shutdown()
    checkpoint.resolve_directory()
    if opd is not None:
        opd.teacher.resolve_directory()
    candidate = ModelCheckpoint.from_dict(
        json.loads((output / "models" / f"step-{request['total_steps']}.json").read_text())
    )
    candidate.resolve_directory()
    rounds = json.loads((output / "rounds.json").read_text())
    metrics = [
        json.loads(line) for line in (output / "native-metrics.jsonl").read_text().splitlines()
    ]
    expected = list(range(1, request["total_steps"] + 1))
    if [item["step"] for item in rounds] != expected or [
        item["step"] for item in metrics
    ] != expected:
        raise RuntimeError("native GRPO did not establish every requested sampling/update round")
    for record in metrics:
        for field in (
            "actor/loss",
            "actor/grad_norm",
            "actor/lr",
            "hebe/max_rollout_old_logprob_error",
            "hebe/nonzero_advantage_tokens",
            *(
                ("actor/pg_loss", "actor/distillation/loss", "opd/teacher_scored_rows")
                if opd is not None
                else ()
            ),
            *(("rewardflow/graph_groups",) if algorithm == "rewardflow" else ()),
        ):
            value = record["data"].get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise RuntimeError(f"native GRPO produced absent/nonfinite {field}")
    if algorithm == "codapo":
        for step, record in zip(expected, metrics, strict=True):
            values = record["data"]
            weight = values.get("episode/codapo_weight_mean")
            key = "codapo_selected_count" if step % 2 else "codapo_reorganized_count"
            count = values.get(f"episode/{key}")
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or type(count) is not int
                or count < 1
            ):
                raise RuntimeError(f"CoDaPO update {step} lacks weight or selection evidence")
    result = {
        "status": "complete",
        "algorithm": algorithm,
        "parent_policy": asdict(checkpoint.policy),
        "completed_steps": request["total_steps"],
        "checkpoint": asdict(candidate),
        "runtime": runtime,
        **(
            {"rewardflow_dependencies": {"networkx": version("networkx")}}
            if algorithm == "rewardflow"
            else {}
        ),
        "rounds": rounds,
        "metrics": metrics,
        "training_resume_supported": False,
    }
    with (output / "result.json").open("x") as target:
        json.dump(result, target, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    run_request(json.loads(Path(sys.argv[1]).read_text()))

"""Isolated native GRPO job; model updates stay in Apollo, sampling stays in Diana."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.integrations.apollo.provenance import verify_runtime
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.integrations.huggingface import validate_checkpoint
from alphahebe.search.model.sampling import SamplingPlan


def run_request(request):
    if set(request) - {"harness"} != {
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
    harness = (
        ModelHarnessConfig(**request["harness"]) if request.get("harness") is not None else None
    )
    if harness is not None and (harness.name != "hebe_opencode" or harness.version != "1"):
        raise ValueError("GRPO only supports the explicit hebe_opencode live-token harness")
    for name in ("total_steps", "micro_batch_size", "max_prompt_tokens"):
        if type(request[name]) is not int or request[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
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
    model_path = validate_checkpoint(checkpoint)
    output = Path(request["output_dir"])
    if (
        not output.is_absolute()
        or output.exists()
        or output.resolve().is_relative_to(model_path.resolve())
    ):
        raise ValueError("GRPO output must be a new absolute directory outside the baseline")
    runtime = verify_runtime()

    import ray
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from verl.trainer.main_ppo import run_ppo

    from alphahebe.integrations.apollo.grpo_runner import DianaTaskRunner

    if ray.is_initialized():
        raise RuntimeError("training must own its isolated Ray cluster")
    if "CUDA_VISIBLE_DEVICES" not in os.environ or torch.cuda.device_count() != 1:
        raise RuntimeError("select exactly one GPU explicitly for this first GRPO adapter")
    config_path = Path(runtime["origins"]["alphaapollo"]) / "alphaapollo/learning/on_policy/configs"
    with initialize_config_dir(config_dir=str(config_path), version_base=None):
        config = compose(
            config_name="alphaapollo_on_policy",
            overrides=[
                "hydra.searchpath=[pkg://verl.trainer.config]",
            ],
        )
    overrides = {
        "alphahebe": request,
        "alphaapollo.use_invalid_action_penalty": False,
        "actor_rollout_ref.model.path": str(model_path),
        "actor_rollout_ref.model.trust_remote_code": False,
        "actor_rollout_ref.model.use_remove_padding": False,
        "actor_rollout_ref.model.enable_gradient_checkpointing": False,
        # Variable turn counts must not create synthetic rows. One microbatch
        # per native optimizer minibatch; the collector rejects nondivisible rows.
        "actor_rollout_ref.actor.ppo_mini_batch_size": request["micro_batch_size"]
        if harness
        else trajectories,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": request["micro_batch_size"],
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.optim.lr": lr,
        "actor_rollout_ref.actor.optim.weight_decay": 0.0,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.entropy_coeff": 0.0,
        "actor_rollout_ref.actor.fsdp_config.use_torch_compile": False,
        "actor_rollout_ref.actor.checkpoint.save_contents": [
            "model",
            "optimizer",
            "extra",
            "hf_model",
        ],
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
        "algorithm.adv_estimator": "grpo",
        "algorithm.use_kl_in_reward": False,
        "reward.reward_model.enable": False,
        "reward.num_workers": 1,
        "trainer.n_gpus_per_node": 1,
        "trainer.nnodes": 1,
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
        "trainer.experiment_name": "grpo",
        "trainer.balance_batch": False,
    }
    if harness is not None:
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
    for key, value in overrides.items():
        OmegaConf.update(
            config,
            key,
            value,
            merge=False,
            force_add=key in {"alphahebe", "actor_rollout_ref.actor.fsdp_config.mixed_precision"},
        )
    OmegaConf.resolve(config)
    output.mkdir(parents=True, mode=0o700)
    (output / "request.json").write_text(json.dumps(request, indent=2))
    (output / "resolved-config.yaml").write_text(OmegaConf.to_yaml(config, resolve=True))
    env = get_ppo_ray_runtime_env()
    env.setdefault("env_vars", {})["VERL_FILE_LOGGER_PATH"] = str(output / "native-metrics.jsonl")
    if harness is not None:
        # FP32 alone is insufficient: vLLM's default Triton attention uses tl.dot
        # without IEEE input precision. FLEX honors torch's FP32 precision policy.
        # A retained long-context row differed by 0.140 with default attention vs
        # 0.00024 with FLEX. Keep the independent per-round likelihood gate too.
        env["env_vars"]["VLLM_ATTENTION_BACKEND"] = "FLEX_ATTENTION"
    # Ray's Unix socket names exceed AF_UNIX limits under long experiment paths.
    # Keep its task-owned diagnostics at a short path and record that location.
    ray_directory = tempfile.mkdtemp(prefix="hebe-ray-", dir="/tmp")
    (output / "ray-runtime.json").write_text(
        json.dumps({"directory": ray_directory, "runtime_env": env}, indent=2)
    )
    try:
        # address='local' must never attach this job to an existing user cluster.
        ray.init(
            address="local",
            num_cpus=8,
            num_gpus=1,
            include_dashboard=False,
            object_store_memory=256 * 1024 * 1024,
            _temp_dir=ray_directory,
            runtime_env=env,
        )
        run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(DianaTaskRunner))
    finally:
        ray.shutdown()
    checkpoint.verify()
    candidate = ModelCheckpoint.from_dict(
        json.loads((output / "models" / f"step-{request['total_steps']}.json").read_text())
    )
    candidate.verify()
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
        ):
            value = record["data"].get(field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise RuntimeError(f"native GRPO produced absent/nonfinite {field}")
    result = {
        "status": "complete",
        "algorithm": "grpo",
        "parent_policy": asdict(checkpoint.policy),
        "completed_steps": request["total_steps"],
        "checkpoint": asdict(candidate),
        "runtime": runtime,
        "rounds": rounds,
        "metrics": metrics,
        "training_resume_supported": False,
    }
    with (output / "result.json").open("x") as target:
        json.dump(result, target, indent=2, allow_nan=False)
    return result


if __name__ == "__main__":
    run_request(json.loads(Path(sys.argv[1]).read_text()))

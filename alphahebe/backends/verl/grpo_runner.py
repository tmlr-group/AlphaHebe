"""Native GRPO updates with a Diana-owned collector and checkpoint publication."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import ray
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from verl.trainer.main_ppo_v0 import BaseTaskRunner
from verl.utils.config import validate_config
from verl.workers.rollout.vllm_rollout import vllm_async_server

from alphahebe.artifacts.model import ModelCheckpoint, PolicyIdentity
from alphahebe.backends.verl.export_precision import preserve_export_precision
from alphahebe.backends.verl.lora_export import publish_lora_checkpoint
from alphahebe.backends.verl.trainer import StepwisePPOTrainer
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.model_config import ModelHarnessConfig
from alphahebe.integrations.diana.training.collector import DianaCollector
from alphahebe.integrations.huggingface import capture_checkpoint, resolve_checkpoint
from alphahebe.model_opt_methods.grpo.advantages import episode_advantages
from alphahebe.model_opt_methods.grpo.evidence import record_training_boundary
from alphahebe.search.model.sampling import SamplingPlan


class SamplingTaskDataset(Dataset):
    """Only dispatch identities enter the trainer loader; task content stays with Diana."""

    def __init__(self, task_ids):
        self.task_ids = tuple(task_ids)

    def __len__(self):
        return len(self.task_ids)

    def __getitem__(self, index):
        return {"dummy_tensor": torch.zeros(1), "task_id": self.task_ids[index]}


class HebeVLLMHttpServer(vllm_async_server.vLLMHttpServer):
    """Expose an explicit engine close before Ray disposes its server actor."""

    async def launch_server(self, *args, **kwargs):
        engine = self.config.get("engine_kwargs", {}).get("vllm", {})
        capture = (
            engine.get("worker_cls")
            == "alphahebe.integrations.diana.route_capture.RouteCaptureWorker"
        )
        if not capture:
            return await super().launch_server(*args, **kwargs)
        if not self.config.enable_rollout_routing_replay or not engine.get(
            "enable_return_routed_experts"
        ):
            raise ValueError("native route capture requires both engine and response flags")
        # The pinned version guard correctly rejects unpatched 0.19.1. This
        # explicit worker/scheduler pair fixes both sides of its hybrid buffer.
        # The engine flag remains enabled; restore the response flag before use.
        original_config = self.config
        self.config = replace(original_config, enable_rollout_routing_replay=False)
        try:
            return await super().launch_server(*args, **kwargs)
        finally:
            self.config = original_config

    async def shutdown_engine(self):
        engine = getattr(self, "engine", None)
        if engine is not None:
            engine.shutdown()
            self.engine = None


class HebeVLLMReplica(vllm_async_server.vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(HebeVLLMHttpServer)


class DianaGRPOTrainer(StepwisePPOTrainer):
    def init_workers(self):
        # This job runs in its own process. Limit the override to construction;
        # the pinned verl manager otherwise has no engine-shutdown method.
        original = vllm_async_server.vLLMReplica
        vllm_async_server.vLLMReplica = HebeVLLMReplica
        try:
            super().init_workers()
        finally:
            vllm_async_server.vLLMReplica = original
        self.traj_collector.bind(self)

    def shutdown_rollout_engine(self):
        manager = getattr(self, "llm_server_manager", None)
        if manager is not None:
            ray.get([server.shutdown_engine.remote() for server in manager.server_handles])

    def _validate(self, *args, **kwargs):
        raise RuntimeError("independent model evaluation must run through Hebe/Diana")

    def _sync_rollout_weights(self):
        if self.config.alphahebe.get("replay_rollout_routes", False):
            # The trainer can synchronize twice without an intervening rollout.
            # verl's naive transfer requires sleeping replicas so KV cache does
            # not overlap the actor's temporary full-parameter gathers.
            self.checkpoint_manager.sleep_replicas()
        return super()._sync_rollout_weights()

    def _compute_old_log_prob(self, batch):
        if self.config.alphahebe.get("replay_rollout_routes", False):
            batch.meta_info["hebe_route_mode"] = "native"
            try:
                control, _ = super()._compute_old_log_prob(batch)
                batch.batch["unreplayed_log_probs"] = control.batch["old_log_probs"]
            finally:
                batch.meta_info["hebe_route_mode"] = "replay"
        return super()._compute_old_log_prob(batch)

    def _compute_advantage(self, batch, batch_idx, metrics):
        # Delegate the actual algorithm unchanged; this hook only validates and
        # records the token-native boundary before the actor update.
        if self.traj_collector.harness is None or self._codapo is not None:
            # Apollo CoDaPO scores each active rollout row and carries the
            # trajectory's terminal success on every row. Keep that weighting
            # and likelihood granularity for multi-turn captures too.
            batch = super()._compute_advantage(batch, batch_idx, metrics)
        else:
            batch = episode_advantages(
                batch,
                self.traj_collector.rounds[-1],
                lambda episodes: super(DianaGRPOTrainer, self)._compute_advantage(
                    episodes, batch_idx, metrics
                ),
            )
        metrics.update(
            record_training_boundary(
                batch,
                self.traj_collector.rounds[-1],
                self.traj_collector.output / f"numeric-step-{self.global_steps}.npz",
                max_logprob_error=self.config.alphahebe.get("max_rollout_logprob_error", 0.05),
            )
        )
        return batch

    def _save_checkpoint(self):
        super()._save_checkpoint()
        output = self.traj_collector.output
        native_export = (
            output / "checkpoints" / f"global_step_{self.global_steps}" / "actor" / "huggingface"
        )
        baseline = self.traj_collector.checkpoint
        baseline.resolve_directory()
        destination = output / "models" / f"step-{self.global_steps}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Export actual native weights with the exact tokenizer used by the live
        # collector. save_pretrained may otherwise rewrite tokenizer metadata.
        lora = self.config.alphahebe.get("lora")
        if lora is not None:
            exported = publish_lora_checkpoint(
                baseline, native_export, destination, task_root=output, lora=tuple(lora)
            )
        else:
            original = capture_checkpoint(native_export)
            shutil.copytree(original.resolve_directory(), destination)
            preserve_export_precision(destination)
            for name in set(original.tokenizer_files) | set(original.template_files):
                (destination / name).unlink()
            for name in set(baseline.tokenizer_files) | set(baseline.template_files):
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(baseline.directory) / name, target)
            exported = capture_checkpoint(destination)
        if (exported.policy.tokenizer_digest, exported.policy.chat_template_digest) != (
            baseline.policy.tokenizer_digest,
            baseline.policy.chat_template_digest,
        ):
            raise RuntimeError("exported model does not preserve the live tokenizer/template")
        (destination.parent / f"step-{self.global_steps}.json").write_text(
            json.dumps(asdict(exported), indent=2)
        )


class DianaTaskRunner(BaseTaskRunner):
    def run(self, config):
        request = OmegaConf.to_container(config.alphahebe, resolve=True)
        checkpoint = ModelCheckpoint.from_dict(request["checkpoint"])
        root = resolve_checkpoint(checkpoint)
        plan = dict(request["sampling_plan"])
        plan["policy"] = PolicyIdentity(**plan["policy"])
        plan = SamplingPlan(**plan)
        envelope = EvaluationEnvelope(**request["training_envelope"])
        if plan.policy != checkpoint.policy:
            raise ValueError("GRPO initial policy does not match the checkpoint")
        algorithm = config.algorithm.adv_estimator
        if algorithm not in {"grpo", "codapo"} or config.actor_rollout_ref.rollout.n != 1:
            raise ValueError("GRPO and CoDaPO require Diana-owned sample expansion")
        if config.trainer.val_before_train or config.trainer.test_freq > 0:
            raise ValueError("native trainer validation must remain disabled")
        if (
            config.reward.reward_model.enable
            or config.actor_rollout_ref.actor.use_kl_loss
            or config.algorithm.use_kl_in_reward
        ):
            raise ValueError("first GRPO path uses only the explicitly configured Diana reward")
        validation = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
        validation.data.train_batch_size *= plan.group_size
        validate_config(validation, use_reference_policy=False, use_critic=False)
        _, worker_group = self.add_actor_rollout_worker(config)
        resources = self.init_resource_pool_mgr(config)
        tokenizer = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        collector = DianaCollector(
            checkpoint=checkpoint,
            plan=plan,
            envelope=envelope,
            output=Path(request["output_dir"]),
            tokenizer=tokenizer,
            prompt_length=config.data.max_prompt_length,
            harness=ModelHarnessConfig(**request["harness"])
            if request.get("harness") is not None
            else None,
            micro_batch_size=request["micro_batch_size"],
            world_size=config.trainer.n_gpus_per_node * config.trainer.nnodes,
            replay_rollout_routes=request.get("replay_rollout_routes", False),
            algorithm=algorithm,
        )
        tasks = SamplingTaskDataset(plan.task_ids)
        # Native verl requires a nonempty diagnostic loader even when disabled.
        # It has only public IDs; _validate refuses to score it, preventing it from
        # being confused with independent final evaluation.
        trainer = DianaGRPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=None,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resources,
            ray_worker_group_cls=worker_group,
            train_dataset=tasks,
            val_dataset=tasks,
            traj_collector=collector,
        )
        try:
            trainer.init_workers()
            trainer.fit()
        finally:
            trainer.shutdown_rollout_engine()
        (collector.output / "rounds.json").write_text(json.dumps(collector.rounds, indent=2))

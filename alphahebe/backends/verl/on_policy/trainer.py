# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Native PPO extension for one row per sampled model call.

The collector supplies complete token-native rows and explicit token rewards.
Advantage/loss/worker updates stay on pinned verl implementations; the only
structural fit-loop change is replacing a prompt batch with collected call rows.
Diana owns sampling and held-out evaluation outside this trainer.
"""

from __future__ import annotations

from pprint import pprint

import numpy as np
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.tracking import Tracking

from alphahebe.backends.verl.rollouts.metrics import compute_episode_metrics
from alphahebe.backends.verl.rollouts.publication import (
    RolloutPublication,
    synchronize_rollout_weights,
    tokenizer_fingerprints,
)


class StepwisePPOTrainer(RayPPOTrainer):
    def __init__(self, *args, traj_collector, **kwargs):
        self.traj_collector = traj_collector
        super().__init__(*args, **kwargs)
        self._codapo = None
        if self.config.algorithm.adv_estimator == "codapo":
            from alphahebe.backends.verl.on_policy.codapo import (
                CoDaPOLearning,
                DuplicateBatchDataLoader,
            )
            from alphahebe.optimization.methods.model.codapo import CoDaPOConfig

            self._codapo = CoDaPOLearning(CoDaPOConfig(**self.config.alphahebe.codapo))
            self.train_dataloader = DuplicateBatchDataLoader(self.train_dataloader)
            # The public step budget already counts both actor updates. The base
            # constructor sets the native optimizer schedule from that budget.

    # ---------------------------------------------------------------- algo hooks
    # Algorithm hooks share the native update loop. GRPO passes through the
    # rollout batch and delegates advantage computation directly to verl.
    def _before_rollout(self, batch: DataProto, batch_idx: int, metrics: dict) -> DataProto:
        """Transform the PRE-rollout batch (default: identity). batch_idx is the raw
        dataloader-yield counter (0-based, persists across epochs)."""
        if self._codapo is not None:
            return self._codapo.before_rollout(batch, batch_idx, metrics)
        return batch

    def _compute_advantage(self, batch: DataProto, batch_idx: int, metrics: dict) -> DataProto:
        """Compute advantages (default: verl-native compute_advantage).

        Runs after token_level_scores and optional KL shaping are set in fit(). `metrics` is
        passed so algorithm hooks can emit selection/diagnostic metrics.
        """
        if self._codapo is not None:
            return self._codapo.compute_advantage(
                batch,
                batch_idx,
                metrics,
                normalize=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            )
        return compute_advantage(
            batch,
            adv_estimator=str(self.config.algorithm.adv_estimator),
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            config=self.config.algorithm,
        )

    # ------------------------------------------------------------------ init_workers
    def init_workers(self):
        super().init_workers()
        model_name = str(self.config.actor_rollout_ref.model.path)
        tokenizer_id = str(getattr(self.tokenizer, "name_or_path", model_name))
        tokenizer_fingerprint, chat_template_fingerprint = tokenizer_fingerprints(
            self.tokenizer,
            tokenizer_id,
        )
        self.rollout_publication = RolloutPublication(
            policy_model=model_name,
            tokenizer_id=tokenizer_id,
            tokenizer_fingerprint=tokenizer_fingerprint,
            chat_template_fingerprint=chat_template_fingerprint,
            actor="policy",
        )
        self._rollout_sync_count = 0

    def _sync_rollout_weights(self) -> None:
        """Publish a new identity only after native replica synchronization."""
        self.rollout_publication, self._rollout_sync_count = synchronize_rollout_weights(
            checkpoint_manager=self.checkpoint_manager,
            publication=self.rollout_publication,
            global_step=self.global_steps,
            previous_sync_count=self._rollout_sync_count,
        )

    # ------------------------------------------------------------------ fit
    def fit(self):
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.global_steps = 0
        self._load_checkpoint()
        self._sync_rollout_weights()

        if self.config.trainer.get("val_before_train", True):
            logger.log(self._validate(), step=self.global_steps)
        self.global_steps += 1
        last_val_metrics = None

        # Raw dataloader-yield counter (0-based, persists across epochs). Passed to
        # the algorithm hooks; algorithms may use it to coordinate adjacent yields.
        batch_idx = 0

        for _epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics, timing_raw = {}, {}
                cur_idx = batch_idx
                batch_idx += 1
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.non_tensor_batch["uid"] = np.array(
                    [str(__import__("uuid").uuid4()) for _ in range(len(batch.batch))], dtype=object
                )
                # Live pre-rollout uid, consumed by GRPO advantage grouping (and by
                # algorithm hooks below). Regenerated every iteration -- any uid
                # reasoning must key off the uid VALUE, not row position (verl
                # reorders rows via _balance_batch).

                # Algorithm hook: transform the PRE-rollout batch before
                # rollout dispatch extracts the task fields. Default = identity.
                batch = self._before_rollout(batch, cur_idx, metrics)

                gen_batch = self._get_rollout_batch(batch)
                is_last_step = self.global_steps >= self.total_training_steps

                with marked_timer("step", timing_raw):
                    # ============ rollout seam ============
                    self._sync_rollout_weights()
                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output = self.traj_collector.multi_turn_loop(
                            gen_batch=gen_batch,
                            envs=None,
                            is_train=True,
                        )  # one row per (trajectory, step): uid/traj_uid/rm_scores/
                        # input_ids/attn/resp_mask/pos_ids/multi_modal_inputs (may be empty)
                    self.checkpoint_manager.sleep_replicas()
                    # ============ replace batch with the rollout output ============
                    batch = (
                        gen_batch_output  # replaces verl's batch.repeat(n).union(gen_batch_output)
                    )

                    # The remaining verl helpers are row-agnostic.
                    if "response_mask" not in batch.batch:
                        batch.batch["response_mask"] = compute_response_mask(batch)

                    # Every-step-one-row means a variable row count per batch; verl's
                    # dp dispatch chunks by dp_size and update_actor slices by
                    # ppo_mini_batch_size, both of which require divisibility. Pad to
                    # the next multiple of ppo_mini_batch_size (itself a multiple of
                    # dp_size), and zero the response_mask of the padding rows so
                    # they don't contribute to loss/advantage.
                    _pad_divisor = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
                    batch, _pad_size = pad_dataproto_to_divisor(batch, _pad_divisor)
                    if _pad_size > 0:
                        batch.batch["response_mask"][-_pad_size:] = 0
                        # Neutralize pad rows so they don't bias GRPO groups.
                        # pad_dataproto_to_divisor copies data[:take_size], so each pad
                        # row duplicates a real row's uid AND rm_scores. Zero rm_scores
                        # before token_level_scores=reward_tensor below so
                        # token_level_scores inherits the zeros, and give each pad row
                        # a unique deterministic sentinel uid so it forms its own
                        # singleton GRPO group (verl core_algos.py: len==1 ->
                        # mean=0,std=1 -> advantage=0). The sentinel is deterministic
                        # (not uuid4) so frozen artifacts stay reproducible.
                        if "rm_scores" in batch.batch:
                            batch.batch["rm_scores"][-_pad_size:] = 0
                        for i in range(_pad_size):
                            batch.non_tensor_batch["uid"][-(i + 1)] = (
                                f"__pad_{self.global_steps}_{i}__"
                            )

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1
                    ).tolist()
                    # The actor's compute_log_prob scales logits by 1/temperature to
                    # match rollout sampling (same as verl's native fit()). The
                    # collected batch's meta_info doesn't carry temperature, so set
                    # it explicitly here.
                    batch.meta_info["temperature"] = (
                        self.config.actor_rollout_ref.rollout.temperature
                    )

                    # The sampler/scorer supplies rewards; the trainer must not
                    # infer task outcomes or introduce its own evaluator.
                    with marked_timer("reward", timing_raw, color="yellow"):
                        if "rm_scores" not in batch.batch:
                            raise ValueError("collected rows must provide explicit rm_scores")
                        reward_tensor = batch.batch["rm_scores"]

                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob, _ = self._compute_old_log_prob(batch)
                        old_log_prob.batch.pop("entropys", None)
                        batch = batch.union(old_log_prob)
                    if self.use_reference_policy:
                        batch = batch.union(self._compute_ref_log_prob(batch))
                    if self.use_critic:
                        batch = batch.union(self._compute_values(batch))

                    # ============ advantage ============
                    with marked_timer("adv", timing_raw, color="brown"):
                        batch.batch["token_level_scores"] = reward_tensor
                        if self.config.algorithm.use_kl_in_reward:
                            batch, m = apply_kl_penalty(
                                batch, self.kl_ctrl_in_reward, self.config.algorithm.kl_penalty
                            )
                            metrics.update(m)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Algorithm hook: advantage computation. Default is a
                        # byte-identical call to verl's native compute_advantage (grpo
                        # etc. unaffected); an algorithm may override it to inject `batch` into
                        # its estimator and run even-step top-K selection.
                        batch = self._compute_advantage(batch, cur_idx, metrics)

                        # Episode-level metrics, computed on the UNPADDED view: pad
                        # rows are row-copies that would otherwise inflate per-row
                        # broadcast metrics (e.g. success_rate). Training/advantage/
                        # actor/critic still consume the full padded `batch` (padding
                        # is required for dp/mini-batch divisibility).
                        #
                        # _balance_batch (above) calls batch.reorder() when
                        # balance_batch=true (set in all training configs), so pad rows are
                        # not guaranteed to be at the tail here -- a tail-slice would
                        # leak scattered pad rows in and drop real tail rows instead.
                        # Filter by the pad sentinel uid (written above, before
                        # balancing, and stable across reorder) instead.
                        if _pad_size > 0:
                            _real_idx = np.array(
                                [
                                    i
                                    for i, u in enumerate(batch.non_tensor_batch["uid"])
                                    if not str(u).startswith("__pad_")
                                ]
                            )
                            _unpadded = batch[_real_idx]
                        else:
                            _unpadded = batch
                        metrics.update(compute_episode_metrics(_unpadded))

                    # ============ critic / actor update: reuse base class ============
                    if self.use_critic:
                        metrics.update(
                            reduce_metrics(self._update_critic(batch).meta_info["metrics"])
                        )
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, color="red"):
                            a_out = self._update_actor(batch)
                        metrics.update(reduce_metrics(a_out.meta_info["metrics"]))
                    self._sync_rollout_weights()

                # checkpoint / validate
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    self._save_checkpoint()
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    val_metrics = self._validate()
                    last_val_metrics = val_metrics if is_last_step else last_val_metrics
                    metrics.update(val_metrics)

                logger.log(data=metrics, step=self.global_steps)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    return

    # ------------------------------------------------------ _get_rollout_batch
    def _get_rollout_batch(self, batch: DataProto) -> DataProto:
        """Carry dispatch fields, group IDs and a native sizing tensor together.

        The loader supplies public task IDs and a dummy tensor; sampling owns
        tokenization. Reward metadata is retained after the dispatch fields are
        removed from the input batch, matching the native trainer's key policy.
        """
        reward_keys = {"data_source", "reward_model", "extra_info", "uid"} & set(
            batch.non_tensor_batch.keys()
        )
        non_tensor_pop = list(set(batch.non_tensor_batch.keys()) - reward_keys)
        batch_pop = (
            ["dummy_tensor"] if "dummy_tensor" in batch.batch.keys() else list(batch.batch.keys())
        )
        gen_batch = batch.pop(batch_keys=batch_pop, non_tensor_batch_keys=non_tensor_pop)
        # re-attach reward keys (data_source/reward_model/extra_info/uid) for scoring/grouping
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)
        return gen_batch

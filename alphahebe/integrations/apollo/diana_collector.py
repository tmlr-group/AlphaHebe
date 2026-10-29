"""Diana's native Runner supplies complete GRPO groups to Apollo's trainer.

Only the low-level token client is supplied by the trainer. Task expansion,
sample isolation, public task projection and scoring all execute in Diana.
This collector runs inside the isolated trainer driver, not the public optimizer.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import ray
from alphaapollo.learning.adapters.rollout_tensors import build_rollout_row, stack_to_dataproto
from alphaapollo.learning.rollout_contract import (
    LearningTrajectory,
    LearningTrajectoryBatch,
    LearningTurn,
)

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.apollo.diana_sampling import sample_with_diana
from alphahebe.integrations.diana.artifacts import canonical_bytes
from alphahebe.integrations.diana.execution import EvaluationEnvelope
from alphahebe.integrations.diana.provenance import implementation_identity, plugin_identity
from alphahebe.integrations.diana.sampling import project_training_batch
from alphahebe.search.model.sampling import SamplingPlan


class DianaCollector:
    """Complete-episode GRPO collector with explicit snapshot/dispatch identity."""

    def __init__(
        self,
        *,
        checkpoint: ModelCheckpoint,
        plan: SamplingPlan,
        envelope: EvaluationEnvelope,
        output: Path,
        tokenizer,
        prompt_length: int,
        harness=None,
        micro_batch_size=1,
        world_size=1,
        replay_rollout_routes=False,
    ):
        self.checkpoint = checkpoint
        self.plan = plan
        self.envelope = harness.envelope(envelope) if harness is not None else envelope
        self.output = output
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.harness = harness
        self.micro_batch_size = micro_batch_size
        if type(world_size) is not int or world_size < 1:
            raise ValueError("world_size must be a positive integer")
        self.world_size = world_size
        self.replay_rollout_routes = replay_rollout_routes
        self.trainer = None
        self.client = None
        self.backend = None
        self.postprocessor = None
        self.rounds = []

    def set_generation_backend(self, backend):
        self.backend = backend

    def set_trajectory_postprocessor(self, postprocessor):
        self.postprocessor = postprocessor

    def bind(self, trainer):
        self.trainer = trainer
        self.client = trainer.llm_server_manager.get_client()

    def multi_turn_loop(self, gen_batch, envs, is_train):
        if not is_train or envs is not None:
            raise ValueError(
                "GRPO sampling is training-only; final evaluation belongs to Hebe/Diana"
            )
        if self.trainer is None or self.client is None or self.backend is None:
            raise RuntimeError("Diana collector has no synchronized training client")
        step = self.trainer.global_steps
        if step != len(self.rounds) + 1:
            raise RuntimeError("unexpected GRPO step; in-flight resume is unsupported")
        checkpoint = (
            self.checkpoint
            if step == 1
            else ModelCheckpoint.from_dict(
                json.loads((self.output / "models" / f"step-{step - 1}.json").read_text())
            )
        )
        checkpoint.verify()
        task_ids = tuple(str(task_id) for task_id in gen_batch.non_tensor_batch["task_id"])
        if set(task_ids) != set(self.plan.task_ids) or len(task_ids) != len(self.plan.task_ids):
            raise ValueError("GRPO driver did not dispatch the complete authorized task set")
        groups = dict(zip(task_ids, gen_batch.non_tensor_batch["uid"], strict=True))
        plan = replace(self.plan, round_id=f"{self.plan.round_id}-{step}", policy=checkpoint.policy)
        native_provenance = self.backend.current_provenance
        publication = native_provenance.weights_version
        if not publication.startswith(f"step-{step}-sync-"):
            raise RuntimeError("rollout policy publication is stale")
        round_output = self.output / "sampling" / f"step-{step}"
        round_output.mkdir(parents=True, mode=0o700, exist_ok=False)
        request = {
            "implementation": implementation_identity(),
            "plugin_code": plugin_identity(self.envelope.imports),
            "imports": list(self.envelope.imports),
            "evaluation": {**self.envelope.configuration, "num_samples": plan.group_size},
            "agent": {
                "name": "hebe_training_client",
                "version": "1",
                "config": {"sampling_plan": asdict(plan)},
            },
            "output_dir": str(round_output / "diana"),
            "execution_id": uuid.uuid4().hex,
            "public_metadata_keys": sorted(
                set(self.envelope.public_metadata_keys) | {"sample_index"}
            ),
        }
        # Ray preserves frozen tuples/mappings, unlike the JSON subprocess
        # transport. Give benchmark plugins the same JSON configuration on both
        # paths, including nested problem lists and scorer options.
        request["evaluation"] = json.loads(canonical_bytes(request["evaluation"]))
        if self.harness is not None and self.harness.name in {"hebe_pi", "hebe_deepseek"}:
            from alphahebe.integrations.diana._internal.native_training import record_execution

            record_execution(round_output, request["execution_id"], settings=self.harness.config)
        # A dedicated one-shot process makes the entire Diana round cancellable,
        # including a scorer that hangs after generation. It never updates weights.
        sampling = ray.remote(num_cpus=1, max_calls=1)(sample_with_diana).remote(
            self.client,
            self.tokenizer,
            plan,
            self.prompt_length,
            publication,
            request,
            self.harness,
            self.replay_rollout_routes,
        )
        try:
            result = ray.get(sampling, timeout=self.envelope.timeout_seconds)
        except BaseException:
            ray.cancel(sampling, force=True)
            raise
        finally:
            if self.harness is not None and self.harness.name in {"hebe_pi", "hebe_deepseek"}:
                from alphahebe.integrations.diana._internal.native_training import cleanup_execution

                cleanup_execution(round_output)
            elif self.harness is not None:
                from alphahebe.integrations.diana.opencode_worker import cleanup_worker

                cleanup_worker(round_output)
        batch = project_training_batch(plan, result, algorithm="grpo")
        if any(
            row["metadata"]["hebe_training"].get("policy_publication") != publication
            for row in result["records"]
        ):
            raise ValueError("Diana returned a different live policy publication")
        if self.backend.current_provenance.weights_version != publication:
            raise RuntimeError("policy changed during Diana sampling")
        trajectories = self._trajectories(batch, groups, native_provenance)
        if (
            self.postprocessor is not None
            and self.postprocessor(trajectories, is_train=True) != trajectories
        ):
            raise ValueError("only native GRPO identity postprocessing is supported")
        indexed_turns = [
            (sample, index, turn)
            for sample in batch.samples
            for index, turn in enumerate(sample.turns)
        ]
        if len(indexed_turns) % (self.micro_batch_size * self.world_size):
            raise ValueError(
                "complete multi-turn rows must divide global microbatches; no row padding"
            )
        rows = [
            build_rollout_row(
                prompt_ids=turn.prompt_token_ids,
                response_ids=turn.response_token_ids,
                response_mask=turn.response_mask,
                prompt_length=self.prompt_length,
                response_length=plan.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                response_logprobs=turn.behavior_log_probs,
                reward_score=sample.reward if index == len(sample.turns) - 1 else 0.0,
            )
            for sample, index, turn in indexed_turns
        ]
        batch_bytes = json.dumps(batch.to_dict(), allow_nan=False).encode()
        (round_output / "batch.json").write_bytes(batch_bytes)
        summary = {
            "step": step,
            "policy": asdict(plan.policy),
            "policy_publication": publication,
            "dataset_digest": result["dataset_digest"],
            "batch_sha256": hashlib.sha256(batch_bytes).hexdigest(),
            "samples": len(batch.samples),
            "rewards": [sample.reward for sample in batch.samples],
            "episodes": [
                {
                    "trajectory_id": f"{sample.task_id}:{sample.sample_index}",
                    "group_id": str(groups[sample.task_id]),
                    "turns": len(sample.turns),
                    "reward": sample.reward,
                }
                for sample in batch.samples
            ],
        }
        route_rows = None
        if self.replay_rollout_routes:
            from alphahebe.integrations.apollo._internal.route_evidence import load_route_rows

            route_rows, summary["rollout_routes"] = load_route_rows(
                round_output / "native-calls",
                indexed_turns,
                publication,
                self.prompt_length,
                plan.max_new_tokens,
            )
        (round_output / "identity.json").write_text(json.dumps(summary, indent=2))
        self.rounds.append(summary)
        result = stack_to_dataproto(
            rows,
            provenances=[native_provenance] * len(rows),
            non_tensors={
                "hebe_policy": np.array([asdict(plan.policy)] * len(rows), dtype=object),
                "uid": np.array(
                    [groups[sample.task_id] for sample, _, _ in indexed_turns], dtype=object
                ),
                "traj_uid": np.array(
                    [f"{sample.task_id}:{sample.sample_index}" for sample, _, _ in indexed_turns],
                    dtype=object,
                ),
                "turn_index": np.array([index for _, index, _ in indexed_turns]),
                "task_id": np.array(
                    [sample.task_id for sample, _, _ in indexed_turns], dtype=object
                ),
                "data_source": np.array(["alphadiana"] * len(rows), dtype=object),
            },
        )
        if route_rows is not None:
            import torch

            result.batch["routed_experts"] = torch.from_numpy(route_rows)
        return result

    def _trajectories(self, batch, groups, native_provenance):
        trajectories = []
        for sample in batch.samples:
            if self.harness is None and len(sample.turns) != 1:
                raise ValueError("first GRPO integration supports one trainable call per sample")
            trajectories.append(
                LearningTrajectory(
                    task_id=sample.task_id,
                    trajectory_id=f"{sample.task_id}:{sample.sample_index}",
                    group_id=str(groups[sample.task_id]),
                    sample_id=sample.sample_index,
                    data_source="alphadiana",
                    initial_observation=None,
                    termination_reason="episode_complete",
                    turns=tuple(
                        LearningTurn(
                            original_step_index=index,
                            generated_text=self.tokenizer.decode(turn.response_token_ids),
                            reasoning_text=None,
                            finish_reason=None,
                            tool_calls=(),
                            generation_usage={},
                            generation_metadata={
                                "training_reward": sample.reward,
                                "turn_index": index,
                            },
                            prompt_token_ids=turn.prompt_token_ids,
                            response_token_ids=turn.response_token_ids,
                            rollout_logprobs=turn.behavior_log_probs,
                            executed_action=None,
                            pre_action_observation=None,
                            raw_observation=None,
                            next_prompt=None,
                            raw_env_reward=None,
                            environment_done=False,
                            done=index == len(sample.turns) - 1,
                            terminal_success=None,
                            termination_reason="episode_complete"
                            if index == len(sample.turns) - 1
                            else None,
                            response_format_valid=True,
                            env_action_valid=True,
                            environment_metadata={},
                            provenance=native_provenance,
                        )
                        for index, turn in enumerate(sample.turns)
                    ),
                )
            )
        return LearningTrajectoryBatch(tuple(trajectories))

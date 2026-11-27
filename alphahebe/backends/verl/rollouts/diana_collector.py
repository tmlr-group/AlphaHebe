"""Diana's native Runner supplies complete on-policy groups to the native trainer.

Only the low-level token client is supplied by the trainer. Task expansion,
sample isolation, public task projection and scoring all execute in Diana.
This collector runs inside the isolated trainer driver, not the public optimizer.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic

import numpy as np
import ray

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.rollouts.rollout_tensors import build_rollout_row, stack_to_dataproto
from alphahebe.integrations.diana.runtime.artifacts import canonical_bytes
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.diana.runtime.provenance import (
    implementation_identity,
    plugin_identity,
    verify_runtime,
)
from alphahebe.integrations.diana.training.batch_sampling import project_training_batch
from alphahebe.integrations.diana.training.sampling import sample_with_diana
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan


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
        algorithm="grpo",
        rewardflow=None,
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
        self.algorithm = algorithm
        self.rewardflow = rewardflow
        self.trainer = None
        self.client = None
        self.rounds = []

    def bind(self, trainer):
        self.trainer = trainer
        self.client = trainer.llm_server_manager.get_client()

    def multi_turn_loop(self, gen_batch, envs, is_train):
        if not is_train or envs is not None:
            raise ValueError(
                "GRPO sampling is training-only; final evaluation belongs to Hebe/Diana"
            )
        if self.trainer is None or self.client is None:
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
        checkpoint.resolve_directory()
        task_ids = tuple(gen_batch.non_tensor_batch["task_id"])
        group_ids = tuple(gen_batch.non_tensor_batch["uid"])
        codapo = self.algorithm == "codapo"
        authorized = set(self.plan.task_ids)
        dispatched = set(task_ids)
        focused = codapo and step % 2 == 0
        if (
            not task_ids
            or len(task_ids) != len(self.plan.task_ids)
            or len(set(group_ids)) != len(task_ids)
            or not dispatched <= authorized
            or (not focused and dispatched != authorized)
        ):
            raise ValueError("trainer did not dispatch the authorized task groups")
        expected_keys = None
        if focused:
            keys = gen_batch.non_tensor_batch.get("question_key")
            if keys is None:
                raise ValueError("CoDaPO focused dispatch lacks the selected question identity")
            expected_keys = dict(zip(task_ids, keys, strict=True))
        native_provenance = self.trainer.rollout_publication
        publication = native_provenance.weights_version
        if not publication.startswith(f"step-{step}-sync-"):
            raise RuntimeError("rollout policy publication is stale")
        round_output = self.output / "sampling" / f"step-{step}"
        round_output.mkdir(parents=True, mode=0o700, exist_ok=False)

        # Diana expands each unique task once per run. Layer repeated dispatches
        # into fresh runs without renaming benchmark tasks or coalescing groups.
        copies = defaultdict(int)
        waves = []
        for position, (task, group) in enumerate(zip(task_ids, group_ids, strict=True)):
            index = copies[task]
            if index == len(waves):
                waves.append({})
            waves[index][task] = (position, group)
            copies[task] += 1

        captured = []
        captures = []
        rewardflow_rows = None
        timeout = self.envelope.timeout_seconds
        deadline = None if timeout is None else monotonic() + timeout
        for index, wave in enumerate(waves):
            directory = round_output / f"capture-{index}" if codapo else round_output
            round_id = f"{self.plan.round_id}-{step}"
            if codapo:
                directory.mkdir(mode=0o700)
                round_id = f"{round_id}-{index}"
            plan = replace(
                self.plan, task_ids=tuple(wave), round_id=round_id, policy=checkpoint.policy
            )
            batch, result = self._capture(plan, directory, publication, deadline=deadline)
            if self.trainer.rollout_publication != native_provenance:
                raise RuntimeError("policy changed during Diana sampling")
            question_keys = result.get("question_keys")
            if codapo and (
                not isinstance(question_keys, dict)
                or set(question_keys) != set(wave)
                or (
                    expected_keys is not None
                    and any(question_keys[task] != expected_keys[task] for task in wave)
                )
            ):
                raise ValueError("Diana question identity changed across the CoDaPO pair")
            if self.harness is None and any(len(sample.turns) != 1 for sample in batch.samples):
                raise ValueError("single-turn sampling requires one trainable call per sample")
            batch_bytes = json.dumps(batch.to_dict(), allow_nan=False).encode()
            (directory / "batch.json").write_bytes(batch_bytes)
            capture = {
                "batch_path": (directory / "batch.json").relative_to(round_output).as_posix(),
                "batch_sha256": hashlib.sha256(batch_bytes).hexdigest(),
                "dataset_digest": result["dataset_digest"],
            }
            if self.rewardflow is not None:
                from alphahebe.backends.verl.on_policy.rewardflow import prepare_rewardflow
                from alphahebe.integrations.diana.training.rewardflow import project_rewardflow

                projected = project_rewardflow(result["records"], batch)
                groups = {task: group for task, (_, group) in wave.items()}
                rewardflow_rows, metrics = prepare_rewardflow(
                    batch.samples, projected, groups, self.rewardflow
                )
                graph_bytes = canonical_bytes(projected)
                (directory / "rewardflow.json").write_bytes(graph_bytes)
                capture["rewardflow"] = metrics
                capture["rewardflow_sha256"] = hashlib.sha256(graph_bytes).hexdigest()
            if codapo:
                # project_training_batch already rejected every non-valid row.
                capture["invalid_executions"] = 0
            if self.replay_rollout_routes:
                from alphahebe.backends.verl._internal.route_evidence import load_route_rows

                indexed = [
                    (sample, turn_index, turn)
                    for sample in batch.samples
                    for turn_index, turn in enumerate(sample.turns)
                ]
                routes, capture["rollout_routes"] = load_route_rows(
                    directory / "native-calls",
                    indexed,
                    publication,
                    self.prompt_length,
                    plan.max_new_tokens,
                )
            else:
                routes = [None] * sum(len(sample.turns) for sample in batch.samples)
            route_offset = 0
            for sample in batch.samples:
                position, group = wave[sample.task_id]
                key = question_keys[sample.task_id] if codapo else None
                next_offset = route_offset + len(sample.turns)
                captured.append((position, group, sample, key, routes[route_offset:next_offset]))
                route_offset = next_offset
            captures.append(capture)

        if codapo:
            captured.sort(key=lambda item: (item[0], item[2].sample_index))
        rows, episodes, route_rows = [], [], []
        columns = defaultdict(list)
        for position, group, sample, key, routes in captured:
            trajectory = f"{sample.task_id}:{sample.sample_index}"
            if codapo:
                trajectory = f"{position}:{trajectory}"
            episodes.append(
                {
                    "trajectory_id": trajectory,
                    "group_id": str(group),
                    "turns": len(sample.turns),
                    "reward": sample.reward,
                    **({"task_id": sample.task_id, "success": sample.success} if codapo else {}),
                }
            )
            for turn_index, (turn, route) in enumerate(zip(sample.turns, routes, strict=True)):
                rows.append(
                    build_rollout_row(
                        prompt_ids=turn.prompt_token_ids,
                        response_ids=turn.response_token_ids,
                        response_mask=turn.response_mask,
                        prompt_length=self.prompt_length,
                        response_length=self.plan.max_new_tokens,
                        pad_token_id=self.tokenizer.pad_token_id,
                        response_logprobs=turn.behavior_log_probs,
                        # Apollo CoDaPO places the episode score on each active call.
                        reward_score=sample.reward
                        if codapo or turn_index == len(sample.turns) - 1
                        else 0.0,
                    )
                )
                route_rows.append(route)
                columns["uid"].append(group)
                columns["traj_uid"].append(trajectory)
                columns["turn_index"].append(turn_index)
                columns["task_id"].append(sample.task_id)
                if codapo:
                    columns["question_key"].append(key)
                    columns["is_success_terminal"].append(sample.success)
        if len(rows) % (self.micro_batch_size * self.world_size):
            raise ValueError(
                "complete multi-turn rows must divide global microbatches; no row padding"
            )
        summary = {
            "step": step,
            "policy": asdict(checkpoint.policy),
            "policy_publication": publication,
            "samples": len(episodes),
            "rewards": [episode["reward"] for episode in episodes],
            "episodes": episodes,
        }
        if codapo:
            summary.update(captures=captures, dispatch_task_ids=task_ids)
        else:
            summary.update(
                dataset_digest=captures[0]["dataset_digest"],
                batch_sha256=captures[0]["batch_sha256"],
            )
        if self.replay_rollout_routes:
            summary["rollout_routes"] = [
                item for capture in captures for item in capture["rollout_routes"]
            ]
        result = stack_to_dataproto(
            rows,
            provenances=[native_provenance] * len(rows),
            non_tensors={
                **{
                    name: np.array(values, dtype=object)
                    for name, values in columns.items()
                    if name != "turn_index"
                },
                "turn_index": np.array(columns["turn_index"]),
                "hebe_policy": np.array([asdict(checkpoint.policy)] * len(rows), dtype=object),
                "data_source": np.array(["alphadiana"] * len(rows), dtype=object),
            },
        )
        if self.replay_rollout_routes:
            import torch

            result.batch["routed_experts"] = torch.from_numpy(np.stack(route_rows))
        if rewardflow_rows is not None:
            from alphahebe.backends.verl.on_policy.rewardflow import attach_rewardflow_rows

            attach_rewardflow_rows(result, rewardflow_rows)
            summary["rewardflow"] = captures[0]["rewardflow"]
            summary["rewardflow_sha256"] = captures[0]["rewardflow_sha256"]
        (round_output / "identity.json").write_text(json.dumps(summary, indent=2))
        self.rounds.append(summary)
        return result

    def _capture(self, plan, directory, publication, *, deadline):
        request = {
            "implementation": implementation_identity(),
            "runtime": verify_runtime(mode=self.envelope.provenance_mode),
            "provenance_mode": self.envelope.provenance_mode,
            "plugin_code": plugin_identity(self.envelope.imports),
            "imports": list(self.envelope.imports),
            "evaluation": {**self.envelope.configuration, "num_samples": plan.group_size},
            "agent": {
                "name": "hebe_training_client",
                "version": "1",
                "config": {"sampling_plan": asdict(plan)},
            },
            "output_dir": str(directory / "diana"),
            "execution_id": uuid.uuid4().hex,
            "public_metadata_keys": sorted(
                set(self.envelope.public_metadata_keys) | {"sample_index"}
            ),
        }
        # Ray preserves frozen tuples/mappings, unlike the JSON subprocess
        # transport. Give benchmark plugins the same JSON configuration on both
        # paths, including nested problem lists and scorer options.
        request["evaluation"] = json.loads(canonical_bytes(request["evaluation"]))
        timeout = None if deadline is None else deadline - monotonic()
        if timeout is not None and timeout <= 0:
            raise TimeoutError("Diana sampling round exceeded its time budget")
        if self.harness is not None and self.harness.name in {"hebe_pi", "hebe_deepseek"}:
            from alphahebe.integrations.diana._internal.native_training import record_execution

            record_execution(directory, request["execution_id"], settings=self.harness.config)
        # A dedicated one-shot process makes the entire Diana round cancellable,
        # including a scorer that hangs after generation. It never updates weights.
        worker_options = (
            {"training_task_ids": self.plan.task_ids} if self.algorithm == "codapo" else {}
        )
        if self.rewardflow is not None:
            worker_options["capture_rewardflow"] = True
        sampling = None
        try:
            sampling = ray.remote(num_cpus=1, max_calls=1)(sample_with_diana).remote(
                self.client,
                self.tokenizer,
                plan,
                self.prompt_length,
                publication,
                request,
                self.harness,
                self.replay_rollout_routes,
                **worker_options,
            )
            result = ray.get(sampling, timeout=timeout)
        except BaseException:
            if sampling is not None:
                ray.cancel(sampling, force=True)
            raise
        finally:
            if self.harness is not None and self.harness.name in {"hebe_pi", "hebe_deepseek"}:
                from alphahebe.integrations.diana._internal.native_training import cleanup_execution

                cleanup_execution(directory)
            elif self.harness is not None and self.harness.name == "hebe_opencode":
                from alphahebe.integrations.diana.models.opencode_worker import cleanup_worker

                cleanup_worker(directory)
        if result.get("runtime") != request["runtime"]:
            raise RuntimeError("Diana sampling runtime differs from the dispatched identity")
        batch = project_training_batch(plan, result, algorithm=self.algorithm)
        if any(
            row["metadata"]["hebe_training"].get("policy_publication") != publication
            for row in result["records"]
        ):
            raise ValueError("Diana returned a different live policy publication")
        return batch, result

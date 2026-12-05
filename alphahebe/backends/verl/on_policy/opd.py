"""Co-located, sampled-token teacher scoring for the pinned verl actor loss."""

from __future__ import annotations

import asyncio
import logging
import time

import torch
from verl.experimental.teacher_loop.teacher_manager import _pad_teacher_outputs
from verl.utils.ray_utils import auto_await

log = logging.getLogger(__name__)


def opd_overrides(settings, teacher_path, gpu_count, sequence_length, rollout_tp):
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("OPD requires a positive local CUDA device count")
    if settings.teacher_replicas * settings.teacher_tensor_parallel_size != gpu_count:
        raise ValueError("OPD teacher replicas × TP must exactly cover the shared GPU pool")
    if type(rollout_tp) is not int or rollout_tp < 1 or gpu_count % rollout_tp:
        raise ValueError("OPD student TP must divide the shared GPU pool")
    # Native prompt-logprob RPC generates one dummy token beyond the scored context.
    teacher_context = settings.teacher_max_model_len or sequence_length + 1
    if teacher_context <= sequence_length:
        raise ValueError("OPD teacher context must cover the sequence plus one generated token")
    teacher = "distillation.teacher_models.teacher_model"
    return {
        "distillation.enabled": True,
        "distillation.nnodes": 1,
        "distillation.n_gpus_per_node": gpu_count,
        "distillation.distillation_loss.loss_mode": "k1",
        "distillation.distillation_loss.use_policy_gradient": True,
        "distillation.distillation_loss.policy_loss_mode": "vanilla",
        "distillation.distillation_loss.use_task_rewards": settings.use_task_rewards,
        "distillation.distillation_loss.distillation_loss_coef": settings.distillation_loss_coef,
        f"{teacher}.model_path": str(teacher_path),
        f"{teacher}.num_replicas": settings.teacher_replicas,
        f"{teacher}.inference.name": "vllm",
        f"{teacher}.inference.temperature": 1.0,
        f"{teacher}.inference.tensor_model_parallel_size": settings.teacher_tensor_parallel_size,
        f"{teacher}.inference.max_model_len": teacher_context,
        f"{teacher}.inference.max_num_batched_tokens": teacher_context,
        # vLLM requires at least one batched token per concurrent sequence.
        f"{teacher}.inference.max_num_seqs": min(settings.max_inflight_requests, teacher_context),
        f"{teacher}.inference.gpu_memory_utilization": settings.teacher_gpu_memory_utilization,
        f"{teacher}.inference.free_cache_engine": True,
        f"{teacher}.inference.load_format": "safetensors",
        f"{teacher}.inference.enable_prefix_caching": False,
        "actor_rollout_ref.rollout.gpu_memory_utilization": settings.student_gpu_memory_utilization,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.fsdp_config.offload_policy": True,
    }


def validate_opd_tokenizers(student_path, teacher_path):
    from transformers import AutoTokenizer

    student = AutoTokenizer.from_pretrained(
        student_path, local_files_only=True, trust_remote_code=False
    )
    teacher = AutoTokenizer.from_pretrained(
        teacher_path, local_files_only=True, trust_remote_code=False
    )
    if (
        student.get_vocab() != teacher.get_vocab()
        or student.all_special_ids != teacher.all_special_ids
        or student.special_tokens_map != teacher.special_tokens_map
        or student.chat_template != teacher.chat_template
    ):
        raise ValueError("OPD student and teacher resolve to different tokenizers/templates")


def shared_pool(config, mapping):
    from verl.single_controller.ray.base import ResourcePoolManager
    from verl.trainer.ppo.ray_trainer import Role
    from verl.utils.config import omega_conf_to_dataclass

    gpus = config.trainer.n_gpus_per_node
    if (
        type(gpus) is not int
        or gpus < 1
        or type(config.trainer.nnodes) is not int
        or config.trainer.nnodes != 1
        or config.distillation.n_gpus_per_node != gpus
        or config.distillation.nnodes != 1
        or set(config.distillation.teacher_models) != {"teacher_model"}
        or config.reward.reward_model.enable_resource_pool
        or not mapping
        or set(mapping.values()) != {"global_pool"}
    ):
        raise ValueError("OPD requires a single teacher and a single shared local GPU pool")
    native = omega_conf_to_dataclass(config.distillation)
    (teacher,) = native.teacher_models.values()
    if (
        not native.enabled
        or native.distillation_loss.loss_mode != "k1"
        or not native.distillation_loss.use_policy_gradient
        or native.distillation_loss.policy_loss_mode != "vanilla"
        or teacher.world_size != gpus
        or teacher.inference.temperature != 1.0
        or not teacher.inference.free_cache_engine
        or not teacher.inference.enable_sleep_mode
    ):
        raise ValueError("OPD requires native sampled-token k1 PG and sleeping teacher replicas")
    return ResourcePoolManager(
        resource_pool_spec={"global_pool": [gpus]},
        mapping={**mapping, Role.TeacherModel: "global_pool"},
        max_colocate_count=3,
    )


async def _replica_phase(replicas, operation, timeout):
    async def run(replica):
        await asyncio.wait_for(getattr(replica, operation)(), timeout=timeout)

    results = await asyncio.gather(*(run(replica) for replica in replicas), return_exceptions=True)
    failures = [item for item in results if isinstance(item, BaseException)]
    if failures:
        for failure in failures[1:]:
            log.error("Additional OPD %s error: %r", operation, failure)
        raise failures[0]


async def _score_rows(rows, scorer, *, max_inflight, timeout):
    semaphore = asyncio.Semaphore(max_inflight)

    async def score(index, tokens):
        async with semaphore:
            ids, logprobs = await scorer.compute_teacher_logprobs_single(sequence_ids=tokens)
            if ids.shape != (len(tokens), 1) or logprobs.shape != ids.shape:
                raise ValueError("OPD teacher did not return exactly one logprob per token")
            if (
                ids[:, 0].tolist() != [*tokens[1:], 0]
                or logprobs[-1, 0].item() != 0
                or not torch.isfinite(logprobs).all()
            ):
                raise ValueError("OPD teacher causal targets or logprobs do not match the request")
            return index, ids, logprobs

    tasks = [asyncio.create_task(score(index, tokens)) for index, _, _, tokens in rows]
    try:
        return await asyncio.wait_for(asyncio.gather(*tasks), timeout=timeout)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@auto_await
async def score_teacher(batch, scorer, replicas, settings, pad_token_id):
    """Publish teacher fields only after every request and replica sleep succeeds."""
    tensors = batch.batch
    prompt_width = tensors["prompts"].shape[-1]
    response_width = tensors["responses"].shape[-1]
    rows = []
    for index, (prompt, response, attention, mask) in enumerate(
        zip(
            tensors["prompts"],
            tensors["responses"],
            tensors["attention_mask"],
            tensors["response_mask"],
            strict=True,
        )
    ):
        if not mask.any():
            continue
        prompt_mask, response_attention = attention.bool().split([prompt_width, response_width])
        prompt_ids = prompt[prompt_mask].tolist()
        response_ids = response[response_attention].tolist()
        if (
            not prompt_ids
            or not response_ids
            or not prompt_mask[-len(prompt_ids) :].all()
            or not response_attention[: len(response_ids)].all()
            or (mask.bool() & ~response_attention).any()
        ):
            raise ValueError("OPD requires left-padded prompts and right-padded native responses")
        rows.append((index, len(prompt_ids), len(response_ids), prompt_ids + response_ids))
    if not rows or not replicas:
        raise ValueError("OPD requires trainable token rows and initialized teacher replicas")

    timeout = settings.phase_timeout_seconds
    started = time.monotonic()
    scoring = False
    try:
        await _replica_phase(replicas, "wake_up", timeout)
        scoring = True
        woke = time.monotonic()
        scored = await _score_rows(
            rows, scorer, max_inflight=settings.max_inflight_requests, timeout=timeout
        )
        scored_at = time.monotonic()
    except BaseException as primary:
        if scoring:
            try:
                await _replica_phase(replicas, "abort_all_requests", timeout)
            except BaseException as cleanup:
                log.error("OPD teacher request abort failed: %r", cleanup)
        # Wake may have failed after allocating memory on the failing replica.
        try:
            await _replica_phase(replicas, "sleep", timeout)
        except BaseException as cleanup:
            if hasattr(primary, "add_note"):
                primary.add_note(f"OPD teacher sleep also failed: {cleanup!r}")
            log.error("OPD teacher cleanup failed: %r", cleanup)
        raise
    await _replica_phase(replicas, "sleep", timeout)
    slept = time.monotonic()

    shape = (len(batch), prompt_width + response_width, 1)
    teacher_ids = torch.full(shape, pad_token_id, dtype=torch.int32)
    teacher_logprobs = torch.zeros(shape, dtype=torch.float32)
    for (row, prompt_length, response_length, _), (index, ids, logprobs) in zip(
        rows, scored, strict=True
    ):
        if index != row:
            raise RuntimeError("OPD teacher scoring changed row order")
        teacher_ids[index : index + 1], teacher_logprobs[index : index + 1] = _pad_teacher_outputs(
            ids,
            logprobs,
            prompt_width,
            response_width,
            prompt_length,
            response_length,
            pad_token_id,
        )
    tensors["teacher_ids"] = teacher_ids
    tensors["teacher_logprobs"] = teacher_logprobs
    return {
        "opd/teacher_scored_rows": len(rows),
        "opd/teacher_replicas": len(replicas),
        "opd/teacher_wake_seconds": woke - started,
        "opd/teacher_score_seconds": scored_at - woke,
        "opd/teacher_sleep_seconds": slept - scored_at,
    }

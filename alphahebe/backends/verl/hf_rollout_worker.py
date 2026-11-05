"""Hebe-owned verl placement, rollout and weight-sync policy for HF generation.

Core owns model loading and generation. This optional adapter owns the pinned
verl interfaces and converts the neutral result to verl's TokenOutput.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal as _signal
import sys as _sys

import ray
from alphacore.inference.huggingface import HFServerActor as CoreHFServerActor
from alphacore.inference.huggingface import _first_eos_index as _first_eos_index
from alphacore.inference.huggingface import _load_checked as _load_checked
from alphacore.inference.huggingface import _Req as _Req
from verl.single_controller.base.decorator import Dispatch, register
from verl.workers.engine_workers import ActorRolloutRefWorker
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.replica import RolloutReplica, RolloutReplicaRegistry, TokenOutput

logger = logging.getLogger(__name__)

# Debug aid: `kill -USR1 <worker_pid>` dumps all-thread Python tracebacks to stderr (Ray captures
# them into the run log) — lets you localize a hung worker WITHOUT sudo (py-spy needs ptrace). Zero
# overhead unless signaled. This is how the update_weights all_gather deadlock (see HFServerAdapter.
# update_weights) was pinned to rank0-in-collective / rank1-idle.
try:
    import faulthandler as _faulthandler

    _faulthandler.register(_signal.SIGUSR1, file=_sys.stderr, all_threads=True)
except Exception as _e:  # pragma: no cover
    logger.debug("faulthandler SIGUSR1 hook not installed: %s", _e)


class HFServerActor(CoreHFServerActor):
    """Expose Core generation through verl's response contract."""

    async def generate(self, *args, **kwargs):
        output = await super().generate(*args, **kwargs)
        return TokenOutput(token_ids=output.token_ids, stop_reason=output.stop_reason)


def _hf_server_name(rollout_name, replica_rank, node_rank=0):
    return f"{rollout_name}_server_{replica_rank}_{node_rank}"


class HFReplica(RolloutReplica):
    """Creates a standalone HFServerActor (Ray named actor) per replica node."""

    async def launch_servers(self):
        rollout_name = self.config.name
        # single-node smoke: node_rank 0; multi-node would iterate worker node_ids like vLLM.
        name = _hf_server_name(rollout_name, self.replica_rank, node_rank=0)
        model_path = (
            self.model_config.get("local_path") or self.model_config.get("path")
            if hasattr(self.model_config, "get")
            else None
        )
        trust = (
            bool(self.model_config.get("trust_remote_code", False))
            if hasattr(self.model_config, "get")
            else True
        )
        resp_len = self.config.response_length
        # Stage 2/3 knobs live in the mutable engine_kwargs dict (no verl dataclass edit needed).
        ek = dict(getattr(self.config, "engine_kwargs", None) or {})
        device_map = self._resolve_device_map(ek)
        max_batch = int(ek.get("max_batch_size", 16))
        max_wait = float(ek.get("max_wait_ms", 5.0))
        # Multi-node detection via the replica's workers' REAL Ray node ids.
        # RolloutReplica.nnodes (world_size // gpus_per_replica_node) is a PER-REPLICA logical
        # count — always 1 when TP=DP=PP=1 — NOT the number of physical Ray nodes, so it can
        # never detect a multi-node trainer. If the server actor (no node affinity) landed on
        # a different node than the worker that pushes weights, the CUDA-IPC push would hang
        # or fail. Query the workers' node ids (as sglang/vLLM do): if they span
        # >1 node, the HF path can't safely do node-local CUDA-IPC weight push -> reject; otherwise
        # pin the server actor to that single node (NodeAffinitySchedulingStrategy below) so Ray
        # co-locates it with the workers.
        workers = list(getattr(self, "workers", None) or [])
        if workers:
            node_ids = await asyncio.gather(
                *[
                    w.__ray_call__.remote(lambda _self: ray.get_runtime_context().get_node_id())
                    for w in workers
                ]
            )
            distinct_nodes = set(node_ids)
            if len(distinct_nodes) > 1:
                raise NotImplementedError(
                    "HF-rollout multi-node replicas are not supported: CUDA-IPC weight push is "
                    f"node-local, but this replica's workers span {len(distinct_nodes)} Ray nodes. "
                    "Use single-node replicas, or implement cross-node weight transfer."
                )
            server_node_id = node_ids[0]
        else:
            # No worker handles (not hybrid mode): bind to this process's node as the best available
            # co-location; we couldn't run the multi-node check, so log it.
            server_node_id = ray.get_runtime_context().get_node_id()
            logger.warning(
                "HFReplica: self.workers empty; binding server to this node (%s) without "
                "a multi-node check.",
                server_node_id,
            )
        # Stage-3 device_map + multi-replica: accelerate's "auto" does NOT know replica boundaries,
        # so multiple replicas would each span ALL visible GPUs → OOM pile-on. Reject clearly until
        # CUDA_VISIBLE_DEVICES is restricted per replica.
        if device_map not in (None, False) and int(getattr(self, "gpus_per_node", 1)) > int(
            getattr(self, "gpus_per_replica_node", 1)
        ):
            raise NotImplementedError(
                "HF-rollout device_map + multi-replica: accelerate device_map='auto' "
                "ignores replica boundaries → replicas pile on the same GPUs (OOM). "
                "Use single-replica, or restrict each actor's CUDA_VISIBLE_DEVICES "
                "to its replica's GPUs."
            )
        device = None
        if device_map in (None, False):
            gprn = int(getattr(self, "gpus_per_replica_node", 1))
            device = self.replica_rank * gprn
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        server = (
            ray.remote(HFServerActor)
            .options(
                name=name,
                # Pin the server actor to the replica's node: without
                # affinity, Ray could schedule it on a different node than the worker
                # that pushes weights, and the CUDA-IPC weight push
                # (load_weights_from_ipc) would fail/hang across nodes. soft=False so Ray
                # honors the placement instead of falling back to any node.
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=server_node_id, soft=False
                ),
                # Inherit the parent's CUDA_VISIBLE_DEVICES (like vLLMHttpServer) so the
                # server shares the actor worker's GPUs instead of being GPU-isolated by Ray.
                runtime_env={"env_vars": {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}},
                # Stage 2 prerequisite: let verl's N concurrent generate.remote() land as coroutines
                # (Ray default max_concurrency=1 would serialize them at the dispatch
                # layer). RolloutReplica defines max_concurrency = max(1000,
                # max_num_seqs+16) (replica.py:256-260).
                max_concurrency=self.max_concurrency,
            )
            .remote(
                model_path=model_path,
                trust_remote_code=trust,
                response_length=resp_len,
                max_batch_size=max_batch,
                max_wait_ms=max_wait,
                device_map=device_map,
                device=device,
            )
        )
        self.servers = [server]
        self._server_handle = server
        self._server_address = name
        logger.info(
            "HFReplica launched HFServerActor: %s (max_batch=%d, max_wait_ms=%.1f, device_map=%s)",
            name,
            max_batch,
            max_wait,
            device_map,
        )

    def _resolve_device_map(self, engine_kwargs):
        """Stage 3: None = single-GPU fast path; otherwise HF device_map ('auto' / explicit)."""
        dm = engine_kwargs.get("device_map", None)
        if dm in (None, "null", "", "none"):
            return None
        if dm is True or dm == "auto":
            return "auto"
        return dm  # e.g. "0,1" / list / dict — passthrough to HF

    def _get_server_name_prefix(self):
        return f"{self.config.name}_"


# --------------------------------------------------------------------------- #
# HF ServerAdapter: bound to worker.self.rollout. Pushes actor weights to the HF server over Ray.
# --------------------------------------------------------------------------- #
class HFServerAdapter(BaseRollout):
    """Weight-sync adapter. update_weights pushes the actor's per-tensor params to the HF server
    (resolved by deterministic Ray named-actor name). resume/release are no-ops (shared nothing
    between actor and the HF server process except the pushed weights)."""

    def __init__(self, config=None, model_config=None, device_mesh=None, replica_rank=0, **kwargs):
        super().__init__(config=config, model_config=model_config, device_mesh=device_mesh)
        rollout_name = getattr(config, "name", "hf") if config is not None else "hf"
        # Derive replica/rank the way verl's ServerAdapter does: the rollout engine's
        # per-replica world size is tp*pp; replica_rank = RANK // rollout_world_size
        # (which replica),
        # rollout_rank = RANK % rollout_world_size (rank within it). The server name uses
        # replica_rank so it matches HFReplica.launch_servers' _server_{replica}_0, and each
        # replica's rank-0 pushes to its OWN server — otherwise with DP>1 only replica-0's server is
        # ever updated and the others serve STALE weights. (Prior code used global RANK as
        # rollout_rank, so rank-1 in a 2-replica TP=1 setup drained+returned and hf_server_1_0 was
        # never updated.)
        rank = int(os.environ.get("RANK", 0))
        tp = int(getattr(config, "tensor_model_parallel_size", 1)) if config is not None else 1
        dp = int(getattr(config, "data_parallel_size", 1)) if config is not None else 1
        pp = int(getattr(config, "pipeline_model_parallel_size", 1)) if config is not None else 1
        _rws, self.replica_rank, self.rollout_rank = self._derive_ranks(rank, tp, dp, pp)
        self._server_name = _hf_server_name(rollout_name, self.replica_rank, node_rank=0)
        self._server_handle = None

    @staticmethod
    def _derive_ranks(rank, tp, dp, pp):
        """verl ServerAdapter rank derivation: the rollout engine's per-replica
        world size is tp*dp*pp (mcore/verl RolloutReplica.world_size = tp*dp*pp, layout
        workers[r*world_size:(r+1)*world_size] — replica.py:107-111,139). replica_rank = rank //
        rollout_world_size (which replica), rollout_rank = rank % rollout_world_size (rank within
        it). Each replica's rank-0 pushes to its OWN server. The world size MUST include
        dp: omitting it resolves non-existent server names for dp>1.

        Returns ``(rollout_world_size, replica_rank, rollout_rank)``."""
        rollout_world_size = max(1, tp * dp * pp)
        return rollout_world_size, rank // rollout_world_size, rank % rollout_world_size

    def _ensure_server_handle(self):
        if self._server_handle is None:
            self._server_handle = ray.get_actor(self._server_name)
        return self._server_handle

    async def update_weights(self, weights, global_steps=None, **kwargs):
        # `weights` is a LAZY generator; iterating it runs `get_per_tensor_param -> full_tensor()`,
        # an NCCL all_gather COLLECTIVE (transformer_impl.py:838-846). EVERY rank must iterate it in
        # lockstep — if a non-rank-0 returns without iterating, rank0's all_gather
        # DEADLOCKS (found via faulthandler: rank0 pinned in transformer_impl.py:841
        # <genexpr>, rank1 idle). So non-rank-0 must still drain the generator (driving
        # the collective) before returning. Single-GPU is fine
        # because the only rank IS rank0 and the all_gather is a self-gather.
        if self.rollout_rank != 0:
            for (
                _
            ) in weights:  # rank!=0: drive the all_gather collective in lockstep, discard results
                pass
            return {}
        # rank0: ship CUDA-IPC handles over Ray RPC (TRT-LLM style, trtllm_rollout.py:506-520). Ray
        # ships KB handles, not GB; HFServerActor rebuilds each tensor on the same GPU (zero copy).
        # .detach().clone() so each handle owns stable storage; the clone is freed once the server's
        # load_state_dict has copied it (load_state_dict does param.copy_ — an in-place copy, so the
        # IPC-mapped source is safe to release after ray.get returns).
        #
        # Chunked push: pushing every param at once materializes EVERY param as a clone
        # simultaneously and holds them until the RPC returns -> a FULL model copy on
        # rank0's GPU on top of the resident model (~2x peak — the OOM point as models
        # grow). Push in byte-bounded chunks instead: each chunk's clones drop (handles
        # go out of scope) before the next chunk is built, so peak clone memory ~= one
        # chunk, not the whole model.
        #
        # This does NOT perturb the all_gather collective: `weights` drives one all_gather
        # PER ITEM (inside full_tensor, at next() time), and each item's all_gather has
        # ALREADY completed by the time we build its handle. Chunking only inserts ray.get
        # waits between groups of items; rank!=0 still drains the full generator (it
        # blocks at each all_gather until rank0 arrives).
        # Chunk size via engine_kwargs.weight_push_chunk_bytes (default 1 GiB; set very large to
        # recover the all-at-once behavior for small models that prefer one round-trip).
        from torch.multiprocessing.reductions import reduce_tensor

        cfg = getattr(self, "config", None)
        ek = getattr(cfg, "engine_kwargs", None) or {}
        chunk_bytes = int(ek.get("weight_push_chunk_bytes") or (1024**3))
        server = self._ensure_server_handle()
        # Pause generation for the WHOLE chunk sequence (each chunk's load takes the gen lock
        # individually — without the bracket, a batch between chunks sees torn weights).
        ray.get(server.set_updating.remote(True))
        try:
            chunk = []
            used = 0
            for name, t in weights:
                chunk.append((name, t))
                used += t.numel() * t.element_size()
                if used >= chunk_bytes:
                    handles = [(n, reduce_tensor(x.detach().clone())) for n, x in chunk]
                    ray.get(server.load_weights_from_ipc.remote(handles, global_steps=global_steps))
                    chunk = []
                    used = 0
            if chunk:
                handles = [(n, reduce_tensor(x.detach().clone())) for n, x in chunk]
                ray.get(server.load_weights_from_ipc.remote(handles, global_steps=global_steps))
        finally:
            ray.get(server.set_updating.remote(False))
        return {}

    async def resume(self, tags=None, *args, **kwargs):
        return None

    async def release(self, *args, **kwargs):
        return None

    async def generate_sequences(self, *args, **kwargs):
        raise NotImplementedError(
            "HFServerAdapter.generate_sequences unused — generation goes via the HFServerActor "
            "Ray-actor generate() (HFReplica._server_handle)."
        )


# --------------------------------------------------------------------------- #
# Worker: builds the actor via super(); self.rollout = HFServerAdapter (weight push only).
# --------------------------------------------------------------------------- #
class HFRolloutWorker(ActorRolloutRefWorker):
    """ActorRolloutRefWorker whose self.rollout is HFServerAdapter (hf path). Generation and
    weight transfer are both handled by the standalone HFServerActor + this adapter."""

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        import verl.workers.engine_workers as _ew

        is_hf = self.config.rollout.get("name", None) == "hf"
        orig_get_rollout_class = _ew.get_rollout_class
        if is_hf:
            _ew.get_rollout_class = lambda name, mode: HFServerAdapter
        try:
            super().init_model()
        finally:
            _ew.get_rollout_class = orig_get_rollout_class


# --------------------------------------------------------------------------- #
# Register 'hf' on import.
# --------------------------------------------------------------------------- #
def _load_hf():
    return HFReplica


def ensure_hf_registered():
    """Reject a different provider under the same pinned verl rollout key."""
    loader = RolloutReplicaRegistry._registry.get("hf")
    if loader is not None and loader() is not HFReplica:
        raise RuntimeError("verl rollout key 'hf' is owned by a different provider")
    RolloutReplicaRegistry.register("hf", _load_hf)


ensure_hf_registered()


# Legacy class spelling remains the same object for module compatibility.
AAHFRolloutWorker = HFRolloutWorker

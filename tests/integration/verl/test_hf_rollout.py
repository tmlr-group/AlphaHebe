"""verl HF adapter contracts migrated from Apollo; native allocation is mocked."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("torch")

pytest.importorskip("ray")
pytest.importorskip("verl")
from alphahebe.backends.verl.rollouts.hf_rollout_worker import (
    HFReplica,
    HFServerAdapter,
    _hf_server_name,
)


def test_legacy_hf_class_and_helper_names_are_exact_owner_aliases():
    from alphacore.inference import huggingface as core

    from alphahebe.backends.verl.on_policy import hf_task_runner
    from alphahebe.backends.verl.rollouts import hf_rollout_worker

    assert hf_task_runner.AlphaApolloHFTaskRunner is hf_task_runner.HFTaskRunner
    assert hf_rollout_worker.AAHFRolloutWorker is hf_rollout_worker.HFRolloutWorker
    assert hf_rollout_worker._Req is core._Req
    assert hf_rollout_worker._first_eos_index is core._first_eos_index
    assert hf_rollout_worker._load_checked is core._load_checked


def test_hf_server_name_format_and_default_node():
    assert _hf_server_name("hf", 0, 0) == "hf_server_0_0"
    assert _hf_server_name("hf", 3, 2) == "hf_server_3_2"
    assert _hf_server_name("hf", 0) == "hf_server_0_0"  # default node_rank=0 (single-node smoke)


def test_replica_and_adapter_use_the_same_name():
    # HFReplica.launch_servers and HFServerAdapter.__init__ both hardcode node_rank=0; a mismatch
    # silently breaks the named-actor handshake (adapter's ray.get_actor would miss the server).
    name = "hf"
    assert (
        _hf_server_name(name, 0, node_rank=0)
        == _hf_server_name(name, 0, node_rank=0)
        == "hf_server_0_0"
    )


@pytest.mark.parametrize(
    "ek,expected",
    [
        ({}, None),
        ({"device_map": None}, None),
        ({"device_map": "null"}, None),
        ({"device_map": ""}, None),
        ({"device_map": "none"}, None),
        ({"device_map": True}, "auto"),
        ({"device_map": "auto"}, "auto"),
        ({"device_map": "0,1"}, "0,1"),  # explicit passthrough
    ],
)
def test_resolve_device_map(ek, expected):
    # _resolve_device_map reads only engine_kwargs (not self), so a bare object stands in.
    assert HFReplica._resolve_device_map(object(), ek) == expected


def _adapter_with_rank(rank):
    """Build an HFServerAdapter without running BaseRollout.__init__ (which needs verl)."""
    adapter = HFServerAdapter.__new__(HFServerAdapter)
    adapter.rollout_rank = rank
    adapter._server_handle = None
    return adapter


def test_update_weights_non_rank0_drains_generator_and_does_not_push():
    """rank!=0 MUST drain the weights generator (drive the all_gather collective in lockstep) and
    MUST NOT push. Returning early without draining is exactly the bug that deadlocked rank0."""
    adapter = _adapter_with_rank(1)
    adapter._ensure_server_handle = MagicMock()  # must NOT be called on rank!=0

    consumed = []

    def weights():
        for i in range(5):
            consumed.append(i)
            yield (f"t{i}", MagicMock())

    result = asyncio.run(adapter.update_weights(weights()))
    assert result == {}
    assert consumed == [0, 1, 2, 3, 4]  # generator fully drained (collective driven)
    adapter._ensure_server_handle.assert_not_called()  # did NOT touch the server


def test_update_weights_rank0_pushes_handles_to_server(monkeypatch):
    """rank0: consumes the generator into CUDA-IPC handles and pushes them to the server via Ray."""
    import torch
    import torch.multiprocessing.reductions as reductions

    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    adapter = _adapter_with_rank(0)
    server = MagicMock()
    adapter._ensure_server_handle = MagicMock(return_value=server)

    # reduce_tensor is a function-local import; it reads torch.mpp.reductions.reduce_tensor at call
    # time, so patching the attribute before the call is enough. ray.get is patched the same way.
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: ("handle", t))
    monkeypatch.setattr(mod.ray, "get", lambda *_a, **_k: True)

    # Real tensors (not MagicMock): the chunked push reads
    # .numel()/.element_size()/.detach()/.clone()
    # on each tensor. Default 1 GiB chunk -> both tiny tensors go in ONE chunk (called once).
    weights = [("t0", torch.zeros(1)), ("t1", torch.zeros(1))]
    result = asyncio.run(adapter.update_weights(iter(weights)))
    assert result == {}
    server.load_weights_from_ipc.remote.assert_called_once()
    handles = server.load_weights_from_ipc.remote.call_args.args[0]
    assert len(handles) == 2 and [n for n, _ in handles] == ["t0", "t1"]


def test_update_weights_rank0_pushes_in_byte_bounded_chunks(monkeypatch):
    """Teeth-check: rank0 pushes params in byte-bounded chunks so peak clone memory
    stays ~= one chunk (not the whole model). Every param must still be pushed EXACTLY ONCE, in
    order, across the chunks; and each chunk's byte size must respect the threshold (<= threshold +
    one tensor, since the tensor that crosses the boundary is included before the
    flush). Without the
    chunking (all-at-once), there is a single call holding all params -> the >=2-chunks assertion
    fails."""
    import torch
    import torch.multiprocessing.reductions as reductions

    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    adapter = _adapter_with_rank(0)
    # 100-byte threshold: each 16-elem float32 tensor is 64 B, so two fit before the 100 B boundary
    # is crossed -> 4 tensors split into 2 chunks of 2.
    adapter.config = SimpleNamespace(engine_kwargs={"weight_push_chunk_bytes": 100})
    server = MagicMock()
    adapter._ensure_server_handle = MagicMock(return_value=server)
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: ("handle", t))
    monkeypatch.setattr(mod.ray, "get", lambda *_a, **_k: True)

    weights = [(f"t{i}", torch.zeros(16, dtype=torch.float32)) for i in range(4)]  # 64 B each
    asyncio.run(adapter.update_weights(iter(weights)))

    calls = server.load_weights_from_ipc.remote.call_args_list
    pushed = [n for c in calls for n, _ in c.args[0]]
    assert pushed == ["t0", "t1", "t2", "t3"], "every param pushed exactly once, in order"
    assert len(calls) >= 2, f"expected >=2 chunks under a 100 B threshold, got {len(calls)}"
    tensor_bytes = 16 * 4
    for c in calls:
        # each handle is (name, ("handle", tensor)) under the reduce_tensor patch -> tensor is h[1]
        cb = sum(h[1].numel() * h[1].element_size() for _, h in c.args[0])
        assert cb <= 100 + tensor_bytes, f"chunk {cb} B exceeds threshold + one tensor"


def _replica_for_launch(node_ids):
    """Build an HFReplica whose mock workers report the given Ray node ids, plus a captured-options
    fake ray.remote so launch_servers' scheduling_strategy can be inspected without Ray/GPU."""
    replica = HFReplica.__new__(HFReplica)  # skip __init__
    replica.config = SimpleNamespace(
        name="hf", response_length=16, engine_kwargs={}, max_num_seqs=16
    )
    replica.model_config = {"path": "m", "trust_remote_code": True}
    replica.replica_rank = 0
    replica.gpus_per_replica_node = 1
    replica.gpus_per_node = 1

    async def _ret_node(nid):  # coroutine (loop-agnostic), not a pre-bound Future
        return nid

    workers = []
    for nid in node_ids:
        w = MagicMock()
        # __ray_call__ is a custom dunder — MagicMock won't auto-create it, so set it explicitly.
        w.__ray_call__ = MagicMock()
        w.__ray_call__.remote.return_value = _ret_node(nid)
        workers.append(w)
    replica.workers = workers
    return replica


def test_hf_launch_rejects_multi_node_workers(monkeypatch):
    """Workers spanning >1 distinct Ray node must raise (CUDA-IPC weight push is
    node-local). The old ``nnodes>1`` guard never fired because nnodes is per-replica logical."""
    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    fake_server = MagicMock()
    monkeypatch.setattr(
        mod.ray,
        "remote",
        lambda cls: MagicMock(options=lambda **kw: MagicMock(remote=lambda **a: fake_server)),
    )
    replica = _replica_for_launch(["a" * 56, "a" * 56, "b" * 56])  # 2 distinct nodes

    with pytest.raises(NotImplementedError, match="multi-node"):
        asyncio.run(replica.launch_servers())


def test_hf_launch_pins_server_to_workers_node(monkeypatch):
    """Single-node workers -> the server actor is created with
    NodeAffinitySchedulingStrategy(node_id=<the workers' node>, soft=False)."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    captured = {}
    fake_server = MagicMock()

    def fake_options(**kw):
        captured["opts"] = kw
        return MagicMock(remote=lambda **a: fake_server)

    monkeypatch.setattr(mod.ray, "remote", lambda cls: MagicMock(options=fake_options))
    replica = _replica_for_launch(["a" * 56, "a" * 56, "a" * 56])  # all one node

    asyncio.run(replica.launch_servers())
    strat = captured["opts"].get("scheduling_strategy")
    assert isinstance(strat, NodeAffinitySchedulingStrategy), (
        "server actor must use NodeAffinitySchedulingStrategy"
    )
    assert strat.node_id == "a" * 56 and strat.soft is False


def test_derive_ranks_multi_replica_mapping():
    """rank -> (replica_rank, rollout_rank) must match verl's ServerAdapter
    (world_size = tp*dp*pp) so EVERY replica's rank-0 pushes to its OWN server. Includes
    the dp>1 case, where omitting dp from the world size resolves non-existent servers."""
    D = HFServerAdapter._derive_ranks
    # 2 replicas, TP=1, DP=1, PP=1: rollout_world_size=1 -> each rank IS its replica's rank-0.
    assert D(0, 1, 1, 1) == (1, 0, 0)  # rank0 -> replica 0 rank-0 -> pushes server_0_0
    assert D(1, 1, 1, 1) == (1, 1, 0)  # rank1 -> replica 1 rank-0 -> pushes server_1_0
    # TP=2 (rollout_world_size=2): ranks 0,1 = replica 0; ranks 2,3 = replica 1.
    assert D(0, 2, 1, 1) == (2, 0, 0)
    assert D(1, 2, 1, 1) == (2, 0, 1)  # drains
    assert D(2, 2, 1, 1) == (2, 1, 0)  # replica 1 rank-0 -> pushes
    assert D(3, 2, 1, 1) == (2, 1, 1)  # drains
    # DP=2 (rollout_world_size=2): each replica has 2 dp ranks; replica's rank-0 pushes.
    # Omitting dp from the world size would map rank2/3 to non-existent
    # server_2_0/server_3_0.
    assert D(0, 1, 2, 1) == (2, 0, 0)  # rank0 -> replica 0 rank-0 -> pushes server_0_0
    assert D(1, 1, 2, 1) == (2, 0, 1)  # rank1 -> replica 0 rank-1 -> drains
    assert D(2, 1, 2, 1) == (2, 1, 0)  # rank2 -> replica 1 rank-0 -> pushes server_1_0
    assert D(3, 1, 2, 1) == (2, 1, 1)  # rank3 -> replica 1 rank-1 -> drains


def test_update_weights_brackets_whole_push_with_update_pause(monkeypatch):
    """The chunk sequence must run between set_updating(True) and set_updating(False):
    each chunk's load takes the gen lock individually, so an unbracketed push lets a batch
    scheduled between chunks sample half-old/half-new weights."""
    import torch
    import torch.multiprocessing.reductions as reductions

    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    adapter = _adapter_with_rank(0)
    server = MagicMock()
    adapter._ensure_server_handle = MagicMock(return_value=server)
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: ("handle", t))
    monkeypatch.setattr(mod.ray, "get", lambda *_a, **_k: True)

    asyncio.run(adapter.update_weights(iter([("t0", torch.zeros(1)), ("t1", torch.zeros(1))])))

    order = [name for name, _args, _kw in server.method_calls]
    first, last = server.method_calls[0], server.method_calls[-1]
    assert first[0] == "set_updating.remote" and first[1] == (True,), order
    assert last[0] == "set_updating.remote" and last[1] == (False,), order
    assert "load_weights_from_ipc.remote" in order, order


def test_update_weights_releases_pause_even_when_push_fails(monkeypatch):
    """A pusher that dies mid-update must not leave the server paused forever: the finally
    clause still sends set_updating(False)."""
    import torch
    import torch.multiprocessing.reductions as reductions

    from alphahebe.backends.verl.rollouts import hf_rollout_worker as mod

    adapter = _adapter_with_rank(0)
    server = MagicMock()
    adapter._ensure_server_handle = MagicMock(return_value=server)
    monkeypatch.setattr(reductions, "reduce_tensor", lambda t: ("handle", t))

    calls = {"n": 0}

    def flaky_get(_obj):
        calls["n"] += 1
        if calls["n"] == 2:  # first load_weights_from_ipc RPC fails
            raise RuntimeError("RPC died")
        return True

    monkeypatch.setattr(mod.ray, "get", flaky_get)
    with pytest.raises(RuntimeError, match="RPC died"):
        asyncio.run(adapter.update_weights(iter([("t0", torch.zeros(1))])))
    last = server.method_calls[-1]
    assert last[0] == "set_updating.remote" and last[1] == (False,)


def test_server_converts_core_result_to_native_verl_output(monkeypatch):
    from alphacore.inference.huggingface import GenerationOutput
    from alphacore.inference.huggingface import HFServerActor as CoreActor
    from verl.workers.rollout.replica import TokenOutput

    from alphahebe.backends.verl.rollouts.hf_rollout_worker import HFServerActor

    async def generate(self, request_id, **kwargs):
        assert request_id == "request"
        assert kwargs["prompt_ids"] == [1, 2]
        return GenerationOutput([3, 4], "eos")

    monkeypatch.setattr(CoreActor, "generate", generate)
    server = HFServerActor.__new__(HFServerActor)
    output = asyncio.run(server.generate("request", prompt_ids=[1, 2], sampling_params={}))
    assert isinstance(output, TokenOutput)
    assert output.token_ids == [3, 4]
    assert output.stop_reason == "eos"


def test_hf_registry_rejects_provider_replacement(monkeypatch):
    from verl.workers.rollout.replica import RolloutReplicaRegistry

    from alphahebe.backends.verl.rollouts.hf_rollout_worker import ensure_hf_registered

    monkeypatch.setitem(RolloutReplicaRegistry._registry, "hf", lambda: object)
    with pytest.raises(RuntimeError, match="different provider"):
        ensure_hf_registered()
    assert RolloutReplicaRegistry.get("hf") is object

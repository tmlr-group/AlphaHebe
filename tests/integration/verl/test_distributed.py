"""Multi-node launch, allocation and worker admission contracts; no GPU required."""

import copy
import json
import sys
from dataclasses import replace

import pytest

from alphahebe.backends.verl.runtime.distributed import (
    DistributedTraining,
    portable_implementation,
    validate_worker_proof,
)
from alphahebe.backends.verl.runtime.sft_node import launch_node


def topology(**changes):
    return DistributedTraining(
        **{
            "nodes": ("10.0.0.1", "10.0.0.2"),
            "gpus_per_node": 2,
            "shared_root": "/shared",
            "ray_address": "10.0.0.1:6379",
            "sft_launcher": ("srun", "--ntasks-per-node=1"),
            **changes,
        }
    )


def runtime():
    return {
        "implementation": {
            "package": "alphahebe",
            "version": "0.2.0",
            "code_digest": "a" * 64,
            "core": {"version": "0.1.4", "code_digest": "b" * 64},
            "python": "3.12.15",
        },
        "commits": {"verl": "pinned"},
        "dependencies": {"torch": "same"},
    }


def proof(cluster):
    return {
        "topology": cluster.to_dict(),
        "driver_runtime": runtime(),
        "workers": [
            {"address": address, "hostname": f"host-{i}", "gpus": 2, "runtime": runtime()}
            for i, address in enumerate(cluster.nodes)
        ],
    }


@pytest.mark.parametrize(
    "changes",
    [
        {"nodes": []},
        {"nodes": ["10.0.0.1"]},
        {"nodes": ["10.0.0.1", "10.0.0.1"]},
        {"nodes": ["127.0.0.1", "10.0.0.2"]},
        {"nodes": ["0.0.0.0", "10.0.0.2"]},
        {"nodes": ["user@host", "10.0.0.2"]},
        {"gpus_per_node": True},
        {"gpus_per_node": 0},
        {"shared_root": "relative"},
        {"shared_root": "/shared/../outside"},
        {"sft_launcher": "srun --nodes=2"},
        {"sft_launcher": ["srun", ""]},
        {"node_rank_env": "not-an-environment-name"},
        {"ray_address": "auto"},
        {"ray_address": "local"},
        {"ray_address": "10.0.0.3:6379"},
        {"ray_address": "10.0.0.1:0"},
        {"master_port": True},
        {"master_port": 0},
        {"timeout_seconds": False},
        {"nodes": ["head.example", "worker.example"]},
        {"communication_env": {"PYTHONPATH": "/injected"}},
        {"communication_env": {"NCCL_SOCKET_IFNAME": 1}},
    ],
)
def test_invalid_topology_is_rejected_without_importing_trainers(changes):
    with pytest.raises((TypeError, ValueError)):
        topology(**changes)


def test_topology_round_trip_and_explicit_algorithm_requirements():
    cluster = topology()
    assert cluster.world_size == 4
    assert DistributedTraining.from_dict(json.loads(json.dumps(cluster.to_dict()))) == cluster
    cluster.validate_algorithm("sft")
    cluster.validate_algorithm("grpo")
    cluster.validate_path("/shared/models/base")
    with pytest.raises(ValueError, match="shared_root"):
        cluster.validate_path("/outside/model")
    for algorithm in ("dpo", "opd", "codapo", "rewardflow"):
        with pytest.raises(ValueError, match="SFT and GRPO"):
            cluster.validate_algorithm(algorithm)
    with pytest.raises(ValueError, match="launcher"):
        replace(cluster, sft_launcher=()).validate_algorithm("sft")
    with pytest.raises(ValueError, match="Ray cluster"):
        replace(cluster, ray_address=None).validate_algorithm("grpo")


def test_worker_admission_requires_the_driver_code_and_all_allocated_hosts():
    cluster = topology()
    record = proof(cluster)
    expected = portable_implementation(runtime()["implementation"])
    validate_worker_proof(cluster, record, expected_implementation=expected)
    corruptions = []
    changed = copy.deepcopy(record)
    changed["workers"].pop()
    corruptions.append(changed)
    for key, value in (
        ("address", "10.0.0.3"),
        ("hostname", "host-0"),
        ("gpus", 1),
        ("gpus", True),
    ):
        changed = copy.deepcopy(record)
        changed["workers"][1][key] = value
        corruptions.append(changed)
    changed = copy.deepcopy(record)
    changed["workers"][1]["runtime"]["implementation"]["code_digest"] = "wrong worker"
    corruptions.append(changed)
    changed = copy.deepcopy(record)
    changed["workers"][1]["runtime"]["dependencies"]["torch"] = "different"
    corruptions.append(changed)
    changed = copy.deepcopy(record)
    for row in [changed["driver_runtime"], *(w["runtime"] for w in changed["workers"])]:
        row["implementation"]["code_digest"] = "same wrong deployment on every node"
    corruptions.append(changed)
    for changed in corruptions:
        with pytest.raises(ValueError):
            validate_worker_proof(cluster, changed, expected_implementation=expected)


def test_sft_launcher_joins_nodes_instead_of_creating_independent_local_groups(
    tmp_path, monkeypatch
):
    cluster = topology(shared_root=str(tmp_path))
    config = tmp_path / "topology.json"
    config.write_text(json.dumps(cluster.to_dict()))
    request = tmp_path / "request.json"
    request.write_text('{"job":"one shared request"}')
    monkeypatch.setenv("ALPHAHEBE_NODE_RANK", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    calls = []
    monkeypatch.setattr("subprocess.run", lambda argv, **kwargs: calls.append((argv, kwargs)))
    launch_node(request, config)
    argv, kwargs = calls.pop()
    assert argv[:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert "--nnodes=2" in argv and "--nproc-per-node=2" in argv
    assert "--node-rank=1" in argv and "--master-addr=10.0.0.1" in argv
    assert "--standalone" not in argv
    assert any(arg.startswith("--rdzv-id=hebe-") for arg in argv)
    assert argv[-3:] == ["alphahebe.backends.verl.offline.sft", str(request), str(config)]
    assert kwargs["check"] is True
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "4,7"
    monkeypatch.setenv("ALPHAHEBE_NODE_RANK", "0")
    launch_node(request, config)
    peer = calls.pop()[0]
    assert next(x for x in argv if x.startswith("--rdzv-id=")) == next(
        x for x in peer if x.startswith("--rdzv-id=")
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    with pytest.raises(ValueError, match="GPU binding"):
        launch_node(request, config)
    monkeypatch.delenv("ALPHAHEBE_NODE_RANK")
    with pytest.raises(ValueError, match="node rank"):
        launch_node(request, config)


def test_sft_join_rejects_mismatched_worker_inputs_and_runtime(tmp_path, monkeypatch):
    from alphahebe.backends.verl.runtime.distributed import attest_sft_ranks

    cluster = topology(gpus_per_node=1, shared_root=str(tmp_path))
    for key, value in {
        "RANK": "0",
        "LOCAL_RANK": "0",
        "GROUP_RANK": "0",
        "WORLD_SIZE": "2",
        "LOCAL_WORLD_SIZE": "1",
    }.items():
        monkeypatch.setenv(key, value)
    peer = {
        "rank": 1,
        "local_rank": 0,
        "node_rank": 1,
        "address": cluster.nodes[1],
        "hostname": "peer-host",
        "gpus": 1,
        "launch_id": "one-launch",
        "batch_sha256": "authorized-input",
        "runtime": runtime(),
    }
    path = tmp_path / "distributed-rank-1.json"
    path.write_text(json.dumps(peer))
    record = attest_sft_ranks(
        cluster, tmp_path, {"batch_sha256": "authorized-input"}, runtime(), "one-launch"
    )
    assert len(record["workers"]) == 2
    assert (tmp_path / "distributed-workers.json").is_file()
    for key, value in [("launch_id", "stale-launch"), ("batch_sha256", "different-input")]:
        changed = copy.deepcopy(peer)
        changed[key] = value
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="different launch or input"):
            attest_sft_ranks(
                cluster, tmp_path, {"batch_sha256": "authorized-input"}, runtime(), "one-launch"
            )
    peer["runtime"]["dependencies"]["torch"] = "wrong"
    path.write_text(json.dumps(peer))
    with pytest.raises(ValueError):
        attest_sft_ranks(
            cluster, tmp_path, {"batch_sha256": "authorized-input"}, runtime(), "one-launch"
        )


def test_communication_flags_reach_node_process_without_overriding_gpu_binding(
    tmp_path, monkeypatch
):
    cluster = topology(shared_root=str(tmp_path), communication_env={"NCCL_IB_DISABLE": "1"})
    config = tmp_path / "topology.json"
    config.write_text(json.dumps(cluster.to_dict()))
    request = tmp_path / "request.json"
    request.write_text("{}")
    monkeypatch.setenv("ALPHAHEBE_NODE_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,7")
    captured = {}
    monkeypatch.setattr("subprocess.run", lambda argv, **kwargs: captured.update(kwargs))
    launch_node(request, config)
    assert captured["env"]["NCCL_IB_DISABLE"] == "1"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "4,7"

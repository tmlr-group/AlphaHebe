"""Explicit, caller-allocated multi-node topology for the native verl trainers."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import secrets
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from alphahebe._internal.json_file import write_json


@dataclass(frozen=True)
class DistributedTraining:
    """A caller-owned cluster and shared workspace; no allocation is implicit.

    The SFT launcher starts one ``sft_node`` process per node and sets
    ``node_rank_env`` on each. GRPO connects only to the explicit Ray address.
    Models, inputs and outputs must live below the shared root on every node.
    """

    nodes: tuple[str, ...]
    gpus_per_node: int
    shared_root: str
    ray_address: str | None = None
    sft_launcher: tuple[str, ...] = ()
    node_rank_env: str = "ALPHAHEBE_NODE_RANK"
    master_port: int = 29500
    timeout_seconds: int = 180
    communication_env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.nodes, (tuple, list)) or len(self.nodes) < 2:
            raise ValueError("distributed training requires at least two explicit nodes")
        nodes = tuple(self.nodes)
        for node in nodes:
            if not isinstance(node, str) or not node or len(node) > 253:
                raise ValueError("invalid distributed node address")
            try:
                address = ipaddress.ip_address(node)
            except ValueError:
                raise ValueError("nodes must be explicit Ray-advertised IP addresses") from None
            else:
                if address.is_loopback or address.is_unspecified or address.is_multicast:
                    raise ValueError("distributed nodes require non-loopback unicast addresses")
        nodes = tuple(str(ipaddress.ip_address(node)) for node in nodes)
        if len(set(nodes)) != len(nodes):
            raise ValueError("distributed nodes must be distinct")
        object.__setattr__(self, "nodes", nodes)
        if type(self.gpus_per_node) is not int or self.gpus_per_node < 1:
            raise ValueError("gpus_per_node must be a positive integer")
        if (
            not isinstance(self.shared_root, str)
            or not Path(self.shared_root).is_absolute()
            or ".." in Path(self.shared_root).parts
        ):
            raise ValueError("shared_root must be an absolute workspace path")
        if not isinstance(self.sft_launcher, (tuple, list)) or any(
            not isinstance(arg, str) or not arg or "\0" in arg for arg in self.sft_launcher
        ):
            raise ValueError("sft_launcher must be an explicit argument vector")
        object.__setattr__(self, "sft_launcher", tuple(self.sft_launcher))
        if not isinstance(self.node_rank_env, str) or not self.node_rank_env.isidentifier():
            raise ValueError("node_rank_env must name the launcher's node-rank environment")
        if type(self.master_port) is not int or not 1024 <= self.master_port <= 65535:
            raise ValueError("master_port must be between 1024 and 65535")
        if type(self.timeout_seconds) is not int or self.timeout_seconds < 1:
            raise ValueError("distributed timeout_seconds must be positive")
        allowed_env = {
            "NCCL_SOCKET_IFNAME",
            "NCCL_SOCKET_FAMILY",
            "NCCL_IB_DISABLE",
            "NCCL_P2P_DISABLE",
            "GLOO_SOCKET_IFNAME",
            "NCCL_DEBUG",
            "TORCH_DISTRIBUTED_DEBUG",
        }
        if not isinstance(self.communication_env, dict) or any(
            key not in allowed_env or not isinstance(value, str) or not value or "\0" in value
            for key, value in self.communication_env.items()
        ):
            raise ValueError(
                "communication_env accepts only explicit NCCL/GLOO communication flags"
            )
        object.__setattr__(self, "communication_env", dict(self.communication_env))
        if self.ray_address is not None:
            endpoint = (
                re.fullmatch(r"(?:\[([^\]]+)\]|([^:\s/@?#]+)):([0-9]+)", self.ray_address)
                if isinstance(self.ray_address, str)
                else None
            )
            if endpoint is None:
                raise ValueError("ray_address must explicitly select a Ray head host and port")
            host = endpoint[1] or endpoint[2]
            try:
                address = ipaddress.ip_address(host)
            except ValueError:
                labels = host.rstrip(".").split(".")
                if (
                    endpoint[1]
                    or len(host) > 253
                    or any(
                        not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                        for label in labels
                    )
                ):
                    raise ValueError("invalid Ray head host") from None
            else:
                if endpoint[1] and address.version != 6:
                    raise ValueError("bracketed Ray head must be an IPv6 address")
                if address.is_unspecified or address.is_multicast:
                    raise ValueError("Ray head requires a unicast address")
            if not 1024 <= int(endpoint[3]) <= 65535:
                raise ValueError("invalid Ray cluster port")

    @property
    def world_size(self):
        return len(self.nodes) * self.gpus_per_node

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise TypeError("distributed topology must be a mapping")
        return cls(**value)

    def validate_algorithm(self, algorithm):
        if algorithm not in {"sft", "grpo"}:
            raise ValueError("multi-node training currently supports SFT and GRPO")
        if algorithm == "sft" and not self.sft_launcher:
            raise ValueError("multi-node SFT requires an explicitly owned scheduler launcher")
        if algorithm == "grpo" and self.ray_address is None:
            raise ValueError("multi-node GRPO requires an explicit caller-owned Ray cluster")

    def validate_path(self, path):
        path = Path(path).resolve()
        if not path.is_relative_to(Path(self.shared_root).resolve()):
            raise ValueError("distributed model and job paths must be below shared_root")


def _runtime_identity(runtime):
    return {key: runtime[key] for key in ("implementation", "commits", "dependencies")}


def portable_implementation(implementation):
    """Bind code and Core without requiring the controller's Python minor version."""
    return {key: implementation[key] for key in ("package", "version", "code_digest", "core")}


def validate_worker_proof(topology, proof, *, expected_implementation=None):
    """Reject missing, substituted or heterogeneous workers before publication."""
    if not isinstance(proof, dict) or proof.get("topology") != topology.to_dict():
        raise ValueError("distributed worker proof uses a different topology")
    workers = proof.get("workers")
    if not isinstance(workers, list) or len(workers) != len(topology.nodes):
        raise ValueError("distributed worker proof omits nodes")
    if any(
        not isinstance(row, dict)
        or not {"address", "hostname", "gpus", "runtime"} <= row.keys()
        or not isinstance(row["hostname"], str)
        or not row["hostname"]
        or type(row["gpus"]) is not int
        for row in workers
    ):
        raise ValueError("malformed distributed worker identity")
    if {row["address"] for row in workers} != set(topology.nodes):
        raise ValueError("distributed worker proof contains unexpected nodes")
    # Earlier v3 records have addresses but no backend node IDs. Preserve their
    # reader contract; new producers supply Ray IDs or torchrun group ranks.
    has_node_ids = ["node_id" in row for row in workers]
    if any(has_node_ids) and not all(has_node_ids):
        raise ValueError("distributed worker proof omits node identities")
    identity_key = "node_id" if all(has_node_ids) else "address"
    node_ids = [row[identity_key] for row in workers]
    if any(not isinstance(node_id, str) or not node_id for node_id in node_ids):
        raise ValueError("malformed distributed node identity")
    if len(set(node_ids)) != len(topology.nodes):
        raise ValueError("distributed workers must use distinct node identities")
    driver = proof.get("driver_runtime")
    if not isinstance(driver, dict):
        raise ValueError("distributed worker proof omits the driver runtime")
    if (
        expected_implementation is not None
        and portable_implementation(driver["implementation"]) != expected_implementation
    ):
        raise ValueError("distributed driver does not match the submitting implementation")
    expected = _runtime_identity(driver)
    for row in workers:
        if row["gpus"] != topology.gpus_per_node:
            raise ValueError("distributed GPU topology differs from the allocation")
        if _runtime_identity(row["runtime"]) != expected:
            raise ValueError("distributed workers have different code or native dependencies")


def _ray_worker_proof(checkpoint, marker, expected):
    import ray

    from alphahebe.artifacts.model import ModelCheckpoint
    from alphahebe.backends.verl.runtime.provenance import verify_runtime

    ModelCheckpoint.from_dict(checkpoint).resolve_directory()
    if hashlib.sha256(Path(marker).read_bytes()).hexdigest() != expected:
        raise ValueError("distributed workspace is missing or does not match the driver")
    return {
        "node_id": ray.get_runtime_context().get_node_id(),
        "hostname": socket.gethostname(),
        "runtime": verify_runtime(),
    }


def attest_ray_workers(ray, topology, checkpoint, output, driver_runtime):
    """Use node-affined CPU tasks to attest the exact allocated Ray GPU nodes."""
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    live = {
        row["NodeManagerAddress"]: row
        for row in ray.nodes()
        if row["Alive"] and row["Resources"].get("GPU", 0)
    }
    if set(live) != set(topology.nodes):
        raise ValueError("Ray cluster GPU nodes do not match the explicitly allocated topology")
    if any(row["Resources"]["GPU"] != topology.gpus_per_node for row in live.values()):
        raise ValueError("Ray cluster exposes a different per-node GPU allocation")
    marker = Path(output) / "distributed-input.json"
    write_json(marker, {"nonce": secrets.token_hex(16), "policy": asdict(checkpoint.policy)})
    expected = hashlib.sha256(marker.read_bytes()).hexdigest()
    pending = [
        ray.remote(num_cpus=0)(_ray_worker_proof)
        .options(scheduling_strategy=NodeAffinitySchedulingStrategy(live[node]["NodeID"], False))
        .remote(asdict(checkpoint), str(marker), expected)
        for node in topology.nodes
    ]
    rows = ray.get(pending, timeout=topology.timeout_seconds)
    if any(
        row.get("node_id") != live[node]["NodeID"]
        for node, row in zip(topology.nodes, rows, strict=True)
    ):
        raise ValueError("Ray worker did not run on its allocated node")
    proof = {
        "topology": topology.to_dict(),
        "driver_runtime": driver_runtime,
        "workers": [
            {**row, "address": node, "gpus": topology.gpus_per_node}
            for node, row in zip(topology.nodes, rows, strict=True)
        ],
    }
    validate_worker_proof(topology, proof)
    write_json(Path(output) / "distributed-workers.json", proof)
    return proof


def attest_sft_ranks(topology, output, request, runtime, launch_id):
    """Join rank identities through the same shared workspace as the SFT inputs."""
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    node_rank = int(os.environ["GROUP_RANK"])
    if (
        int(os.environ["WORLD_SIZE"]) != topology.world_size
        or int(os.environ["LOCAL_WORLD_SIZE"]) != topology.gpus_per_node
        or not 0 <= node_rank < len(topology.nodes)
    ):
        raise ValueError("torchrun ranks do not match the distributed topology")
    row = {
        "rank": rank,
        "local_rank": local_rank,
        "node_rank": node_rank,
        "address": topology.nodes[node_rank],
        "node_id": f"torchrun:{node_rank}",
        "hostname": socket.gethostname(),
        "gpus": topology.gpus_per_node,
        "launch_id": launch_id,
        "batch_sha256": request["batch_sha256"],
        "runtime": runtime,
    }
    output = Path(output)
    write_json(output / f"distributed-rank-{rank}.json", row)
    deadline = time.monotonic() + topology.timeout_seconds
    paths = [output / f"distributed-rank-{i}.json" for i in range(topology.world_size)]
    while not all(path.is_file() for path in paths):
        if time.monotonic() >= deadline:
            raise TimeoutError("not all distributed SFT ranks joined the shared workspace")
        time.sleep(0.05)
    rows = [json.loads(path.read_text()) for path in paths]
    for i, item in enumerate(rows):
        if (
            item["rank"] != i
            or item["node_rank"] != i // topology.gpus_per_node
            or item["local_rank"] != i % topology.gpus_per_node
            or item.get("node_id") != f"torchrun:{item['node_rank']}"
            or item["launch_id"] != launch_id
            or item["batch_sha256"] != request["batch_sha256"]
            or _runtime_identity(item["runtime"]) != _runtime_identity(rows[0]["runtime"])
        ):
            raise ValueError("distributed SFT rank belongs to a different launch or input")
    workers = [item for item in rows if item["local_rank"] == 0]
    proof = {
        "topology": topology.to_dict(),
        "driver_runtime": rows[0]["runtime"],
        "workers": workers,
    }
    validate_worker_proof(topology, proof)
    if rank == 0:
        write_json(output / "distributed-workers.json", proof)
    return proof

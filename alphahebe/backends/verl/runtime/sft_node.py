"""One scheduler task per node, delegating local GPU ranks to torchrun."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from alphahebe._internal.cuda_devices import cuda_devices
from alphahebe.backends.verl.runtime.distributed import DistributedTraining


def launch_node(request_path, topology_path):
    topology = DistributedTraining.from_dict(json.loads(Path(topology_path).read_text()))
    topology.validate_algorithm("sft")
    topology.validate_path(request_path)
    value = os.environ.get(topology.node_rank_env, "")
    if not value.isdecimal() or not 0 <= int(value) < len(topology.nodes):
        raise ValueError("scheduler must set an explicit node rank on every node")
    if len(cuda_devices(os.environ.get("CUDA_VISIBLE_DEVICES", ""))) != topology.gpus_per_node:
        raise ValueError("scheduler GPU binding does not match gpus_per_node")
    launch_id = hashlib.sha256(
        Path(request_path).read_bytes() + Path(topology_path).read_bytes()
    ).hexdigest()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nnodes={len(topology.nodes)}",
            f"--nproc-per-node={topology.gpus_per_node}",
            f"--node-rank={int(value)}",
            f"--master-addr={topology.nodes[0]}",
            f"--master-port={topology.master_port}",
            f"--rdzv-id=hebe-{launch_id}",
            f"--rdzv-conf=timeout={topology.timeout_seconds}",
            "-m",
            "alphahebe.backends.verl.offline.sft",
            str(request_path),
            str(topology_path),
        ],
        check=True,
        env={**os.environ, **topology.communication_env},
    )


if __name__ == "__main__":
    launch_node(*sys.argv[1:])

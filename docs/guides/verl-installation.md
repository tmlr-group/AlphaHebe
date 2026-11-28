# Install the external verl training engine

Hebe uses unmodified official verl v0.9.1 commit
`1876b06d0a3e4e71e06230be10af14492ca8a75b` for native training. The same commit
is recorded in `alphahebe/backends/verl/pin.json`. Hebe's source tree has no
verl submodule. Artifact/history APIs, text optimization and Diana evaluation
do not need this optional training engine.

Use the isolated Python/CUDA environment selected by the
[training profile](baselines.md). Install its declared native dependencies and
the approved Hebe and Diana wheels through the
[package installation procedure](installation.md). A source checkout alone
does not supply Torch, CUDA, FlashAttention, Ray or the selected rollout engine.

## Fetch the pinned source

Choose a new absolute path outside the Hebe checkout. Keep this Git checkout
for the lifetime of the trainer environment; the runtime verifies its actual
import origin, commit and clean working tree before training.

```bash
hebe_verl_source=/absolute/external/verl
hebe_verl_commit=1876b06d0a3e4e71e06230be10af14492ca8a75b

git clone --filter=blob:none --no-checkout \
  https://github.com/verl-project/verl.git "$hebe_verl_source"
git -C "$hebe_verl_source" checkout --detach "$hebe_verl_commit"
test "$(git -C "$hebe_verl_source" remote get-url origin)" = \
  https://github.com/verl-project/verl.git
test "$(git -C "$hebe_verl_source" rev-parse HEAD)" = "$hebe_verl_commit"
test -z "$(git -C "$hebe_verl_source" status --porcelain --untracked-files=all)"
```

## Install and verify the imported checkout

In that isolated trainer environment, install the selected compatible native
dependencies, then bind this checkout with path-based editable mode:

```bash
python -m pip install --config-settings editable_mode=compat -e "$hebe_verl_source"
python -m pip check
python -I - <<'PY'
from alphahebe.backends.verl.runtime.provenance import verify_runtime

runtime = verify_runtime()
print(runtime["origins"]["verl"])
print(runtime["commits"]["verl"])
PY
```

The printed path must be the selected external checkout and the printed commit
must be `1876b06d0a3e4e71e06230be10af14492ca8a75b`. Run the provenance check
outside the source directories as well. Keep the checkout clean after
installation; tracked changes and untracked files are both rejected.

Retain `.git` metadata. A copied package directory or an ordinary wheel/Git-URL
wheel installation does not satisfy the clean-checkout contract. Do not replace
the pin with a floating branch, patch the engine or bypass provenance to make an
environment pass. The trainer's native import/ABI preflight remains a separate
admission check before sampling. These setup commands do not launch training or
establish GPU execution or numerical parity.

## Multi-node SFT and GRPO

`VerlTrainingBackend` accepts an optional `DistributedTraining` topology. Both
methods still execute the pinned verl trainers. SFT uses one scheduler task per
node and torchrun for local GPU ranks; GRPO attaches to a caller-owned Ray
cluster. Existing single-node calls do not change.

Before launch, allocate the GPUs and install identical Hebe/Core wheels, Python,
CUDA dependencies and clean pinned verl checkouts on every node. Use the same
absolute trainer Python path. Models, sampled inputs and outputs need a real
shared filesystem mounted at the same absolute path. Replicated directories
alone are insufficient. Nodes must reach each other's training ports; SSH access
alone does not establish this. Use the scheduler's GPU isolation on each node.

```python
from alphahebe.api import DistributedTraining, VerlTrainingBackend

cluster = DistributedTraining(
    nodes=("10.0.0.1", "10.0.0.2"),  # GPU worker IPs; first worker hosts the SFT rendezvous
    gpus_per_node=2,
    shared_root="/shared/hebe",
    ray_address="10.0.0.10:6379",  # explicit Ray head; may be a separate CPU-only node
    sft_launcher=("srun", "--nodes=2", "--ntasks-per-node=1"),
    node_rank_env="SLURM_PROCID",
    communication_env={"NCCL_SOCKET_IFNAME": "eth0", "GLOO_SOCKET_IFNAME": "eth0"},
)
backend = VerlTrainingBackend(
    "/opt/conda/envs/hebe/bin/python",
    "/shared/hebe/jobs",
    training_envelope,  # the existing bounded sampling/scoring envelope
    gpu="0,1",         # local allocation, not global GPU ordinals
    harness=model_harness,
    distributed=cluster,
)
result = backend.train(request, job_id="update-001")  # existing SFT or GRPO request
```

Use the actual interface name and scheduler configuration for the allocation.
The launcher is an argument vector: Hebe appends its node command. It must start
exactly one command on every node, set a distinct node rank, forward termination,
wait for all nodes and return nonzero if any node fails. Set its rank environment
name explicitly. The example assumes Slurm has already allocated two nodes with
two visible GPUs each; Hebe does not allocate them or change cluster networking.

For GRPO, start a dedicated Ray head at `ray_address` and join the GPU workers
listed in `nodes`, exposing exactly `gpus_per_node` GPUs on each worker. The Ray
head may be a separate CPU-only node; the native training driver still runs on
a GPU worker. Extra GPU nodes remain rejected. Retain ownership of cluster startup,
shutdown and scheduler cleanup, including timeout/cancellation. Hebe disconnects
its driver after the request; it does not stop an externally owned cluster. Do
not attach to a shared production Ray cluster. Inference replicas also need a
reachable node address. On restricted networks, set `VLLM_HOST_IP` separately on
each node before starting Ray; check node name resolution and use a Ray temporary
directory with sufficient disk space and a short Unix socket path.

Baseline YAML accepts the same fields under `training.distributed`. A local
configuration omits that key. Local job/receipt v2 stays unchanged; multi-node
jobs use v3 and retain topology and worker identities. Ray workers use their
Ray node IDs; SFT workers use their torchrun group ranks. Hostnames are diagnostic
labels and may repeat across containers. Historical v3 records without node IDs
remain readable using their recorded worker addresses. Admission rejects missing
nodes, mismatched code/dependencies, unexpected GPU allocation and inaccessible
shared inputs before publishing a trained checkpoint. Only SFT and GRPO support
this topology in the current release. Composed workflows requiring local v2
evidence, including Self-HPO, keep their existing local route.

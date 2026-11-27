> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Issue 69 execution and provenance contracts

This S2 contract draft is grounded in the frozen
[baseline ledger](../development/issue-69-baseline.md). It specifies the next
bounded changes; types and operations described as proposed do not exist yet.
Broad module moves follow these contract tests and producer/consumer agreement.
This is the frozen S2 design record. The linked baseline ledger records completed
increments, including generic provenance and the later DPO/backend separation;
historical problem statements below describe the original baseline.

## Three independent identities

The baseline `integrations.verl.provenance.verify_runtime()` correctly verifies
the actual clean pinned verl checkout, but calls Diana's
`implementation_identity()` for Hebe identity. That helper requires metadata for
`openai`, `httpx`, `datasets`, `scipy` and `pyyaml`. Merely importing no Diana package
does not establish standalone training admission.

The proposed provider-neutral identity owner is `runs/provenance.py`, because
execution and recovery records consume it. It measures these distinct inputs:

| Identity | Producer / consumer | Required behavior |
| --- | --- | --- |
| Hebe/Core implementation | Generic Hebe owner, consumed by fixed jobs and backends | Hash all currently covered executable Python/JSON/YAML/JS/TS/C/Dockerfile/skill resources, excluding `node_modules`; record installed Hebe/Core versions, Core bytes and Python; require only base dependencies |
| Selected backend | `backends/verl` or current integration during migration | Preserve actual import-origin, clean immutable source pin and selected dependency metadata checks; no device/distributed allocation before admission |
| Optional Diana | Diana integration only when selected | Existing trusted pin/anchor, source/wheel byte and worker checks; `source_snapshot` never grants protected promotion authority |

Keep the old Diana public helper's result shape and evaluation dependency meaning
for its existing callers; compose it from the generic measurement rather than
silently weakening it. A new generic/training identity is a new binding, not a
retroactive interpretation of historical digests. Old histories remain readable;
executable recovery with mismatched implementation stays refused. Explicit
new-run migration carries original lineage and never edits original records.

Contract tests must cover base-only identity, unrelated optional metadata absence,
all executable resource mutations, original Diana output shape, actual clean/wrong/
dirty backend source, direct SFT and both DPO entrypoints, Core forwarding and
config-only lazy imports. Missing/invalid configuration errors retain their current
ordering. Trainer imports/device/distributed effects remain after admission.

## One durable job adapter before adaptive workflows

Retain the current `ImprovementJobStore.submit(plan, job_id, run_id)`,
`status(job_id)` and `cancel(job_id)` interface and the `ImprovementPlan` /
`ImprovementJob` records. The first real adapter supports a fixed numeric
configuration-search job using the existing controller and repository. It does
not claim all methods or unsupported trainer continuation.

`RunRepository` remains the durable authority. Add the smallest job reservation,
dispatch and receipt operations there, with versioned records and an explicit
backward-compatible database migration. Do not mislabel a whole optimization job
as a single `TrialExecution`, or create a second JSON status database.
The campaign journal keeps decision/intent/budget accounting; the job record
links its parent campaign and controller run, and derives result references from
the controller's original artifacts, selections and promotions.

Proposed repository operations and their exact roles:

| Operation | Contract |
| --- | --- |
| `reserve_job` | Atomically bind caller job ID, campaign/run ID, request digest, plan digest, resolved execution inputs, parent version and implementation identity. Return existing reservation for the identical request; reject conflicting reuse. Commit before any dispatch. |
| `record_job_dispatch` | Link the owned worker/lease identity to the reservation. A lost acknowledgement leaves reconciliation required; it never proves that work did not start. |
| `get_job` | Read persisted state and linked authoritative receipts without executing an optimizer, model or trainer. Unknown ownership does not imply a measured zero-cost failure. |
| `request_job_cancel` | Persist cancellation intent for the owned execution only. Repeated requests are idempotent. A requested cancellation is not yet completed cleanup. |
| `finish_job` | Atomically bind a terminal receipt to the original reservation and execution. Reject conflicting terminal writes; retain unknown cost and uncertain termination. Derive measured outcomes from loaded/measured artifacts, not process exit. |

Exact method signatures follow existing repository conventions in the implementation
slice, with frozen tests before the adaptive consumer changes. Job identity is
scoped to `(campaign run ID, request_digest)` as in today's tool backend; validate
both the supplied job ID and full digest so a short display ID cannot alias another
request. Standalone callers use the same reservation path without a campaign agent.

The adapter performs the existing fixed operation in an owned bounded child.
Use an existing suitable Core ownership lease for dispatch fencing if the SQLite
reservation alone cannot cover process/restart ownership; coordinate that mechanism
with Core rather than add another lock authority. Do not hold a database transaction
while executing a method. PIDs alone are insufficient to authorize cancellation.
Bounded cleanup must cover the owned nested process group/resources, and receipt
write errors must preserve the primary failure and prevent false promotion.

| Observation on restart | Required action |
| --- | --- |
| No durable reservation | Validate and reserve before dispatch |
| Reserved, dispatch definitely not started by the owner | Explicit owned non-start reconciliation; only then an authorized initial dispatch |
| Dispatch acknowledgement missing or owner unknown | Return uncertain; inspect the original lease/receipt, never blind redispatch |
| Valid completed receipt | Reconcile the original outcome, references and measured usage; zero extra effects |
| Cancel requested, worker still owned/live | Reconcile cancellation/cleanup; do not report cancelled early |
| Process exited, receipt absent | Preserve uncertainty or evidenced failure; no invented result/usage |
| Implementation or source identity changed | Read/export remains available; execution/continuation refuses without an explicit supported transition |

Required meaningful fixtures execute a real bounded local function/subprocess and
cover duplicate/concurrent submit, conflicting digest, intent-write failure before
dispatch, crash before/after dispatch acknowledgement, receipt-write failure, crash
after receipt, cancellation and nested cleanup, and restart with no extra effects.
`FixtureJobStore` remains a protocol test fixture, not adapter acceptance evidence.

## Capability table

| Path | Read/export | Reconcile existing effects | Cancellation | Optimizer/trainer continuation |
| --- | --- | --- | --- | --- |
| Existing repository histories | Supported through readers | Existing execution reservations/receipts | Only through actual owner | Not implied by reading a record |
| Proposed fixed numeric job | Required | Required with stable job/receipt identity | Required for its bounded owned child | Only the existing declared workflow/session checkpoint capability, separately validated |
| Current synchronous model trainer | Checkpoint/history read supported | New job wrapper may reconcile completed receipt | Only if a verified backend/worker capability exists | Explicitly unsupported; preserve current refusal |
| Pi workflow session | Existing bound session recovery | Existing identity/receipt rules | Existing owner teardown | Existing limited recovery only, not generic training continuation |
| Apollo native v1 | Existing public port and consumer contract | Provider-declared episode/runtime semantics | Preserve ownership of injected backend/pools | Do not broaden v1 while moving files |

S7 exposes these capabilities through the service and Core CLI. It adds no parallel
state machine and does not defer the real adapter required by S5.

## Diana capture producer before Hebe consumer

Diana owns native Pi/DeepSeek capture emission. Hebe owns sampling selection,
algorithm-specific batch projection and training admission. The agreed proposed
producer surface is `alphadiana.harness.capture.NATIVE_CAPTURE_API_VERSION = 1`
and its existing `TrainingCapture.from_dict(...).to_dict()` contract. This is
separate from `NATIVE_HARNESS_API_VERSION=1`, which covers configuration and cleanup.
The response carrier remains `Agent.solve(...).metadata["hebe_training"]`; the wire
schema remains `alphadiana.native-training.v1`. No public collector, training loop,
Hebe batch or benchmark scorer is requested from this port.

Native consumer checks in `integrations/diana/_internal/native_training.py` must
still bind `schema`, `harness`, `tokens_native`, `trajectory_complete`, `round_id`,
`task_id`, `sample_index`, `policy`, `sampling_plan`, `model_identity`,
`policy_publication` and `policy_attestation` to the actual owned server and plan.
The cleanup execution identity is persisted before dispatch and cleanup remains
owned by the matching public runtime operation.

`project_training_batch` separately verifies independent samples, group size,
task set, validly scored error-free completed trajectories, exact sampling plan,
and native token turns. `TrainingBatch.validate_for()` retains Hebe's algorithm
rules, including complete GRPO groups and behavior logprobs. Private ground truth
never enters this projection; a matching display name is not model attestation.

The Hebe-owned `hebe_model` and `hebe_opencode` producers do not emit every Diana
native field. Do not silently run them through the stricter native parser or
declare them equivalent. Existing `token_capture.NativeCapture` and endpoint
semantics need comparison before any ownership move; no such move is authorized
by this contract alone. Preserve or explicitly version their existing schema.
Apollo `native_runtime` version 1 is an independent contract and acceptance row.

## Selected local and GPU profiles

`standalone-numeric-local` uses the actual objective `10 + (x - 2)^2`, initial
`x=0`, and the existing configuration adapter/controller behavior in
`tests/fixtures/legacy_examples/workflows/fixed/numeric_demo.py`. Its declared bounds are one iteration, six
trials, 64 tool calls, 30 seconds per candidate and 600 seconds per optimizer
session. Only selected Core/Hebe and Pi dependencies may be present in the worker.
The source example now imports the generic `artifacts.configuration` owner.
The Diana-specific codec keeps its historical identity and native guards in its
optional integration. Installed-worker absence remains required before this is
called standalone acceptance.

Use the cached Qwen2.5-0.5B-Instruct Q4_K_M and llama-b11960 as the initial resource
candidate. Model SHA-256 is
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
Pi uses an explicit custom `base_url`, `api="openai-completions"`, a local-only
credential variable, pinned SDK 0.85.1 and measured Node. Freeze executable/model
paths and hashes, context/output/request limits and generation settings before
the first call. No Codex authentication/default, paid endpoint, download or silent
model substitution is permitted. A tool-protocol preflight must show that the
selected model can use the required tools; file presence alone does not prove it.

This first profile records actual model-driven edits, objective executions,
selected/retained artifact, history export/reload and restart with zero repeated
completed effects. The repeat check is not a held-out benchmark. Record invalid
actions or failure to improve honestly, and explicitly revise a failed profile
before any new bounded attempt. Adaptive acceptance adds actual runtime decisions
over the real job adapter, not scripted fixture outcomes.

`standalone-sft-tiny-cuda` is the later S10 target: extract the provider-neutral
tiny one-layer Llama/tokenizer construction from `verify_sampling.py`, seed 19,
hidden size 32, local weights and no Hub access. Feed four fixed red/blue supervised
rows to the existing offline SFT contract, two steps, learning rate 0.001, batch 4,
microbatch 2, length 64, seed 23, no LoRA, one explicit GPU and a 600-second limit.
The existing `verify_sft.py` uses Diana and is not independent acceptance.
Freeze compatible backend/CUDA/Torch/FlashAttention and export precision before
server execution. Require changed parameters and an attributable full export
loaded in a fresh consumer with Apollo/Diana absent. This proves update/reload
mechanics only; additional affected algorithms and native/distributed rows remain
required. Do not add a CPU/MPS trainer to substitute for S10 evidence.


## SFT/GRPO ownership and compatibility

Whole-trajectory SFT selection is owned by `model_opt_methods.sft.selection`.
GRPO episode advantage projection and strict update evidence are owned by
`model_opt_methods.grpo`. These modules import no trainer or business provider
until an operation actually needs its optional numerical dependencies. Native
verl execution, process jobs, export and rollout integration live in
`backends.verl`. This is an ownership separation, not a new CPU/MPS trainer or
a changed loss, grouping rule, checkpoint policy or optimizer continuation API.

Diana collection and native/OpenCode sampling remain explicitly selected adapters
under `integrations.diana.training`; the backend does not claim independent
Diana-backed training. The optional Apollo `native_runtime` API is separate.

Supported historical leaf imports resolve to the exact canonical module objects,
including existing pickles and monkeypatch boundaries. Historical `-m` commands
retain the same argv, signal handler and entry function. Internal subprocess
selectors use the new backend owner. Hydra callers must use the explicit
`alphahebe.backends.verl.configs` resource package; deriving recipes from an
implementation module's `__file__` is unsupported. All four YAML recipes and the
reviewed Diana/verl pins remain unchanged by this slice.

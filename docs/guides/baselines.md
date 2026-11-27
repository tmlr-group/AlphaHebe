> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Unified baseline experiments

The baseline runner supports unified method/mode configurations under
[`tests/fixtures/legacy_examples/method_templates/`](../../tests/fixtures/legacy_examples/method_templates/) and earlier arm presets under
[`tests/fixtures/legacy_examples/comparison_recipes/`](../../tests/fixtures/legacy_examples/comparison_recipes/). For a unified configuration,
start with [baseline configuration](baseline-migration.md) and the
[route inventory](../reference/baseline-capability-matrix.md).

This guide describes the earlier arm presets. Each arm starts from a frozen
baseline and runs evaluation, harness/prompt optimization, or model training
through the pinned AlphaDiana runtime. Its report records the associated final
evaluation and result.

```bash
python scripts/run_baseline.py run \
  --harness pi \
  --model Qwen/Qwen3.6-35B-A3B \
  --algorithm grpo \
  --benchmark ale_bench \
  --config tests/fixtures/legacy_examples/comparison_recipes/pi_qwen_grpo_ale.yaml \
  --output runs/pi_qwen_grpo_ale
```

The four CLI identity selections (`--harness`, `--model`, `--algorithm`,
`--benchmark`) override the same fields in the YAML configuration; every other
experimental decision lives in the configuration file. Structural keys are
validated strictly: unknown or misspelled keys in any section, `harness.config`
overrides of the frozen `image`/`model`/`api_base`/`api_key` inputs,
declarations of both the literal and the environment-variable form of one input
(for example `image` together with `image_env`), unknown optimizer
connection-override and budget keys, and null optimizer connection-override
values are rejected at load time before anything executes. The GEPA engine options are validated by
the optimizer itself at run start. The fully resolved specification and its digest are
frozen at load time; together with the arm result they are persisted to
`experiment.json` in the output directory when the arm completes.

## Supported matrix

| Choice | Values |
|---|---|
| Harness | `pi`, `deepseek_harness` (rootless Podman, immutable image) |
| Model | any OpenAI-compatible endpoint model (harness arms); local full safetensors checkpoint (SFT/GRPO arms) |
| Algorithm | `none`, `sft`, `grpo`, `gepa`, `meta_harness` |
| Benchmark | `ale_bench`, `hle_verified`, `evox_problems` |

All five arms start independently from the same frozen baseline model and
harness:

| Arm | Model | Harness | What changes |
|---|---|---|---|
| `none` | original checkpoint | original | nothing; final evaluation only |
| `sft` | updated weights | fixed baseline | weights from selected trajectories |
| `grpo` | updated weights | fixed baseline | weights from on-policy group updates |
| `gepa` | original weights | optimized | system prompt |
| `meta_harness` | original weights | optimized | allowlisted extension source file |

Meta-Harness defaults to the tool-using Codex proposer. For OpenAI-compatible
models without reliable Codex tool calls, set
`algorithm.optimizer.proposer.kind: structured_chat` and optionally
`algorithm.optimizer.proposer.max_tokens`. The controller still validates the
source mutation and uses a separate promotion evaluation; a syntactically
valid JSON proposal by itself is not an improvement.

## Split protocol per benchmark

Search feedback and final evaluation are separated by the benchmark's own
protocol, enforced before any execution:

- **ALE-Bench**: search/promotion load the same frozen problem set; search uses
  public-seed evaluation, promotion uses private-seed evaluation (the official
  evaluator judges both; only seed visibility differs). SFT/GRPO additionally
  require disjoint train and held-out problem inventories. ALE's
  `benchmark.config.max_tasks` cap must cover the frozen split inventory
  (coerced with `int()` exactly like the plugin; booleans rejected) — a cap
  that would truncate the split fails preflight. `num_samples` belongs only at
  the structured `benchmark.num_samples` field; a copy inside
  `benchmark.config` is rejected as dead configuration. EvoX rejects a
  `max_tasks` key outright (its plugin never reads one).
- **EvoX problems**: search uses `train`-mode evaluators, promotion uses
  `test`-mode evaluators from the same pinned SkyDiscover checkout. The
  promotion's independence rests entirely on the selected evaluators actually
  distinguishing those modes, and at the pinned revision no validated problem
  does: the SkyDiscover Python backend documents `mode` as ignored (covering
  `circle_packing`), and `third_autocorr_ineq`'s `evaluate.sh` ignores the
  argument (Diana #92's validation record) — so promotion currently replays
  the search evaluation and is not held-out evidence. Treat every EvoX
  promotion score as confirmatory only until an independent split protocol
  is approved.
- **HLE-Verified**: protected final audit; only `--algorithm none` may evaluate
  it. Optimization and training arms are rejected explicitly. Its
  `max_tasks` cap is a dataset-side limit with no runner-frozen inventory,
  so the runner-side cap guard does not apply to it.

## Environment and credentials

Credentials are referenced by environment variable name only; values never
appear in commands, configuration files or persisted reports.
Endpoint base URLs must be absolute HTTP(S) URLs without userinfo, query or
fragment; pass API credentials through the named environment variables instead.

| Variable | Used for |
|---|---|
| `PI_HARNESS_IMAGE`, `DEEPSEEK_HARNESS_IMAGE` | immutable `sha256:<64 hex>` harness image IDs |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | target model endpoint |
| `HF_TOKEN` | gated HLE-Verified dataset access |

Prerequisites per benchmark and harness follow `docs/guides/benchmarks.md` and
`docs/guides/native-harness.md`: rootless Podman with the built native image, Docker
plus the `ale-bench` extra for ALE judging, and a pinned SkyDiscover checkout
for EvoX. The model endpoint itself must accept tool calls: start vLLM with
`--enable-auto-tool-choice` and a matching `--tool-call-parser` (Pi and the
DeepSeek harness send tools with `tool_choice: auto`; a plain chat endpoint
fails every request with HTTP 400).

SFT/GRPO additionally need the isolated trainer environment — Python with
torch, the pinned verl checkout and this exact alphahebe build —
plus the idle GPU(s) selected with `training.gpu` (exported to the trainer job as
`CUDA_VISIBLE_DEVICES`) and `training.python` pointing at that environment's
interpreter. The evaluator preflights that environment before any training
starts; a failed preflight may leave a freshly created output directory that
must be recreated. See `docs/guides/model_learning.md`.

## Outputs

Every arm writes into its output directory:

- `experiment.json` — resolved specification, digest and arm result.
- `summary.json` — arm-level scores, decisions and artifact locations. For
  `--algorithm none`: `score`, `cost`, distinct `task_count` (never
  task×sample records), `samples_per_task` (so
  `successful_samples` ≤ `task_count × samples_per_task`) and sample-level
  `successful_samples` (a total across all records); ALE/EvoX count against
  their frozen id-mapped
  inventories, while HLE-Verified (no task-id mapping by design) derives
  the count from the validated task×sample cross-product itself. For
  SFT/GRPO: aggregate `metrics` (incumbent/candidate/selected promotion
  scores) and separately measured `costs` (training, incumbent and
  candidate evaluation); unknown cost records are preserved as null, and
  item-level protected evidence stays private. Token counts are
  provider-reported: an arm whose provider omitted them reports canonical
  zeros, not a measured zero. GEPA/Meta-Harness summaries carry their own
  key set (`run_id`, `selected_version`, `selected_execution`,
  `baseline_version`, `promoted`, `reason`, `trial_count`) with no score or
  artifacts map; their scores live in the private promotion call journal
  (`private/promotion-calls.json`) and the promotion executor's private
  execution outputs.
- `history/` — the durable run repository (versions, executions, promotions).
- `private/` — run-private material (mode 0o700, access token guarded); for
  the `none` arm this also holds execution-private evidence.
- Arm-specific outputs: `selected/` (harness/config artifacts) or, for SFT/GRPO,
  `exported-model/` (the gate-selected checkpoint manifest) plus
  `private-evaluation/` (promotion evidence) and `jobs/` (isolated trainer job
  directories). When the promotion gate retains the incumbent or rejects the
  final candidate, the unselected candidate is still preserved under
  `exported-candidate/`, clearly named so it can never be mistaken for the
  deliverable.

GEPA/Meta-Harness arms accept `--resume` to recover interrupted optimization
from the durable call journals; resuming requires the original output's run
history, private access token, baseline record and call journals, the same
`run_id` and an unchanged configuration — otherwise rerun into a fresh output
directory. Evaluation and training arms reject `--resume`:
their reruns must be explicit linked replays (`python -m
alphahebe.integrations.diana.runtime.replay` / `DianaModelEvaluator.replay`), never
silent re-execution.

The entrypoint and the `tests/fixtures/legacy_examples/comparison_recipes/` examples live in the repository
checkout; they are not part of the installed wheel. Run `scripts/run_baseline.py`
from the matching Hebe checkout with the approved Diana wheel installed. The
provider must pass Hebe's pin/anchor verification; no Diana submodule is required.

## Current limitations

- `training.harness: hebe_pi` uses the pinned AlphaDiana Pi container for
  multi-turn SFT and GRPO sampling. It requires an immutable local Pi image,
  a checkpoint-owned vLLM environment, explicit GPU selection and the
  supported parser/version profile. SFT captures assistant tokens from every
  turn; GRPO additionally requires native behavior logprobs and a complete
  on-policy group. Other supported checkpoint-v1 harnesses remain available.
- Training sampling is text-only: ALE problems with statement images cannot be
  sampled for training; prefer text-only problems.
- The DeepSeek harness sends `reasoning_effort: high`; endpoints that reject
  that field fail every request.
- Qwen training runs full-weight (safetensors) checkpoints; optional
  `training.lora: {rank, alpha}` trains a low-rank adapter that is merged back
  into a full-weight export on save. SFT and GRPO both accept explicit multiple
  GPU indices; GRPO requires complete groups compatible with the selected
  trainer world size. Adding these keys changes the
  resolved specification digest: receipts recorded before them no longer
  re-verify byte-identically.


### GRPO likelihood tolerance

The Pi and DeepSeek GRPO baseline recipes explicitly set
`training.max_rollout_logprob_error: 1.0`, the agreed maximum absolute
rollout/old-policy log-probability difference for these experiments. Runs still
record the actual difference, the configured limit, and whether the stricter
`0.05` check passed. Acceptance under `1.0` does not establish parity under
`0.05`, two-GPU capacity, or benchmark improvement. Native identity, finite-value,
group completeness and protected evaluation checks are unchanged.

The API fallback remains `0.05` when no limit is specified. Other GRPO recipes
must set `1.0` explicitly to use the same experiment policy; historical receipts
and failed runs are not relabeled.

### DeepSeek native training

Set `harness.name: deepseek_harness` and `training.harness: hebe_deepseek` for
SFT/GRPO. See `tests/fixtures/legacy_examples/comparison_recipes/deepseek_qwen_sft_ale.yaml` and
`tests/fixtures/legacy_examples/comparison_recipes/deepseek_qwen_grpo_ale.yaml`; model paths, image digests and
trainer paths are deployment placeholders. These are recipes, not passed
benchmark results. DeepSeek arms reject generic or Pi sampling substitutions.

Diana owns the actual DeepSeek tool loop and token capture. Hebe binds the
checkpoint/live policy, validates native harness identity and owns promotion;
Hebe/verl only updates weights. The native bridge must be rebuilt from the
trusted standalone Diana checkout at the reviewed pin: training turns reasoning
off explicitly, while ordinary evaluation keeps its existing behavior. Only non-thinking text trajectories are
supported; partial episodes and changed tool-call histories cannot train.

Shared Hebe native lifecycle primitives live in
`integrations/diana/_internal/native_training.py`; Pi and DeepSeek have thin
checkpoint adapters. Cleanup leases now use `native-execution.json`. Diana's
shared capture uses `alphadiana.native-training.v1`. Start fresh training runs:
old Pi capture identities/leases are not migrated and partial training resume
remains unsupported.

### Meta-Harness with a local structured proposer

Codex remains the default. To use a chat-compatible local Qwen endpoint without
Codex tools, add this to an existing Meta-Harness experiment:

```yaml
proposer:
  model: local-qwen
  api_base_env: PROPOSER_BASE_URL
  api_key_env: PROPOSER_API_KEY
  max_tokens: 8192
  request_timeout_s: 300
  timeout_seconds: 600
algorithm:
  name: meta_harness
  optimizer:
    iterations: 3
    objective: Improve the allowed source using training feedback only.
    proposer:
      kind: structured_chat
      enable_thinking: false
```

The target model endpoint stays in `model`. The structured proposer uses chat
completions without tools and returns complete files, a known parent and a
rationale. One format repair is allowed within the same deadline. It never
falls back to Codex. Codex authentication/reasoning options are rejected for this
provider. Node with TypeScript stripping and Bubblewrap are still required for
network-isolated syntax checks; model access does not require the Codex CLI.

For Qwen, explicitly set `enable_thinking: false` as above. The chat endpoint
must support `chat_template_kwargs.enable_thinking` (for example vLLM). Omitting
this option leaves the endpoint default intact for other OpenAI-compatible
providers. This setting participates in replay identity. Raw model responses,
including reasoning, usage and truncation, stay in private proposal diagnostics;
a truncated or refused response cannot become a candidate.

The controller records exact submitted bytes, attempts and syntax results, then
uses the normal Diana candidate evaluation and independent promotion path.
Syntax checks are not runtime-loading evidence or measured improvements. The
proposer kind and prompt/check identities participate in durable search identity;
changing them requires a new run. Existing population projection rules keep
held-out records, evaluator gold and scorer credentials out of model messages.

### Qwen runtime checks

Validate the serving protocol separately from an optimizer benchmark. With an
owned local Qwen service using the `qwen3_coder` tool parser and native token-ID
responses, run:

```bash
export ALPHAHEBE_QWEN_BASE_URL=http://127.0.0.1:8000/v1
export ALPHAHEBE_QWEN_MODEL=your-served-model-name
export ALPHAHEBE_QWEN_CHECKPOINT=/absolute/exact/local/checkpoint
python -m pytest tests/integration/test_qwen_protocol.py -q
# Also set ALPHADIANA_NATIVE_IMAGE to the installed immutable image digest.
python -m pytest tests/integration/diana/optimization/test_meta_harness_native.py -k qwen -q
```

The first check uses real model responses for structured proposals, a two-turn
tool loop, exact local-template/server prompt-token agreement and finite native
logprobs. The second asks that model for an actual Pi/DeepSeek source proposal,
loads its exact bytes inside each native container, then tests independent
promotion, resume and fresh-process replay after deleting the source directory.
Its marker tasks are constructed integration fixtures, not benchmark gains.
These opt-in tests skip when their endpoint or image is absent.

The 35B recipes reserve 65% per GPU for TP=2 serving on 80-GiB A800s.
A real Qwen3.6-35B-A3B load used about 32.86 GiB per GPU: the old 35%
setting failed with negative KV-cache capacity even at an 8,192-token limit.
The 65% profile started and served real requests. This is serving evidence,
not proof that all training/context-size combinations fit; revalidate the
selected model, sequence lengths and colocated trainer before a benchmark.

Serving compatibility does not establish training compatibility. GRPO preflights
the actual installed vLLM version, capture API and tool parser before allocating
trainer workers; it does not silently substitute a newer installation for a
selected 0.19.x profile. Use the pinned verl engine in an isolated
trainer environment. Do not upgrade a shared environment in place.

SFT must use `torchrun --standalone` (or a unique explicit rendezvous ID). Rank
zero initializes the output directory once; other ranks join only the same launch
and request, even if rank zero has already written its files. Reusing a partial
output directory is rejected. Global batches must divide into complete per-GPU
microbatches; otherwise training fails before model allocation instead of dropping
rows through the distributed loader. A passing protocol check still needs actual
SFT/GRPO weight-update, export and held-out-evaluation evidence for the chosen
checkpoint and training stack.

The worker also imports the actual trainer and FlashAttention extension before
collecting trajectories. A version string does not establish CUDA-extension ABI
compatibility: a FlashAttention binary built for another Torch can fail with an
`undefined symbol` error. Rebuild/install the matching extension in the isolated
trainer, preserving the original shared environment. The preflight retains the
underlying import error and publishes no successful training receipt.

For LoRA jobs, preflight also constructs the pinned trainer's PEFT configuration
before sampling. PEFT 0.15.2 imports successfully but rejects the trainer's
`target_parameters` argument after model allocation. Select a PEFT build that
supports this constructor contract; package import alone is insufficient.
GRPO additionally checks that PEFT preserves the relative layer state used by
the pinned verl collector. PEFT 0.21.0 passes construction but returns an empty
adapter at that boundary; 0.18.1 preserves it. The CPU-only probe restores the
caller's random state and checks tensor values, not just key names. Training
provenance records PEFT, FlashAttention and vLLM versions, including absence.

The recipes select vLLM 0.19.1. The 35B serving check at 49,152 tokens is separate
from training acceptance. The trainer now pins unmodified official verl v0.9.1
(`1876b06d0a3e4e71e06230be10af14492ca8a75b`), which permits NumPy 2 and
contains the FP32 synchronization and explicit-false CLI fixes. No personal
verl fork or runtime patch installation is required. This is an explicit
dependency upgrade from the older official `74cebc50` pin.

For the isolated Python 3.12 CUDA profile, resolve Torch 2.10.0, vLLM 0.19.1,
Transformers 5.10.2, tokenizers 0.22.2, PEFT 0.18.1 and NumPy 2.2.6 together
with the pinned verl checkout. Official verl requires Transformers
`>=5.5.3,!=5.6.0,<5.11`; the earlier 5.17.0 environment is not this profile.
Install a FlashAttention build matching Torch, then check the dependency resolver
and actual trainer imports before sampling. See the pinned engine's installation guide and its V0 task-runner interface.

Install the approved Hebe and Diana wheels into the isolated trainer environment
using the [package installation procedure](installation.md). Install the
[external pinned verl checkout](verl-installation.md) outside the Hebe source
tree with path-based editable mode. Retain its Git metadata and verify the
actual imported source against Hebe's packaged pin.

Verify the installed Alpha artifacts against the approved combination again after
provisioning the trainer dependencies. Check imports and pin metadata outside the
source checkout as well as through the standard CLI.

Both SFT and native GRPO initialize the model in FP32 so Qwen's RoPE buffers
are not rounded by an early whole-model cast. This increases initialization
memory, including for LoRA; large-model serving results do not establish that
the same GPUs can train it. BF16 computation/rollout remains a separate setting,
and GRPO retains its likelihood parity gate. Published full-weight exports set
their HF auto-load dtype from the actual saved tensors before artifact capture;
raw trainer output remains intact. Mixed/quantized full-weight exports are
rejected instead of silently narrowing their weights.

Checkpoint-bound native harness settings accept `finalize_at_budget: true`
(default `false`). This forwards Diana's explicit final-call policy: the last
permitted real model request cannot invoke tools, but retains the full message
history and native token evidence. It grants no extra calls and does not accept
unfinished tool trajectories. Retain the option in the experiment configuration
and apply it consistently to baseline and candidate. It changes execution policy,
not the original benchmark verifier or the GRPO likelihood-parity threshold.

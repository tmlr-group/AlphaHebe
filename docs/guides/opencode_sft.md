> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Checkpoint-bound OpenCode SFT

`hebe_opencode` runs the **real AlphaDiana OpenCode harness**, not a replacement
agent loop. AlphaHebe binds a verified local checkpoint and sampling plan; a
separately owned vLLM process serves that checkpoint. OpenCode executes its tools
inside a fresh Docker workspace. Diana remains responsible for task execution
and scoring. The Hebe-owned verl backend performs SFT updates.

```text
checkpoint + SamplingPlan
    → owned local model service
    ↔ Diana / OpenCode ↔ task tools and observations
    → native per-call token capture
    → whole-trajectory SFT selection
    → Hebe / verl SFT → new checkpoint
    → independent Diana evaluation and linked replay
```

## Configure

```python
from alphahebe.integrations.diana.models.config import ModelHarnessConfig

harness = ModelHarnessConfig(
    "hebe_opencode",
    config={
        "inference_python": "/absolute/inference-env/bin/python",
        "inference_library_path": "/absolute/optional/native/libraries",
        "controller_image": "sha256:<full local Docker image ID>",
        "max_model_len": 8192,
        "max_model_calls": 8,
        "gpu_memory_utilization": 0.35,
        "startup_timeout": 240,
        "timeout": 180,
    },
)
```

Pass the same harness to `VerlTrainingBackend` and `DianaModelEvaluator`.
The envelope imports the adapter automatically. Select one idle physical GPU
using `CUDA_VISIBLE_DEVICES`; evaluator `device` must be `cuda`.

No remote API URL or credentials are accepted. The adapter starts its own
loopback-only model service with ephemeral authentication, verifies the checkpoint
before and after execution, and stops the service on teardown. The subprocess
inherits Diana's owned process group for cancellation cleanup.

The first implementation requires the **vLLM 0.12.0 native-token API** in the
inference environment, separately from the existing SFT trainer environment.
It uses the Hermes tool parser, non-thinking chat rendering, and text-only models.
Sampling temperature, per-call output limit and seed come from `SamplingPlan`;
CLI sampling defaults do not override that authority. Context and model-call
limits are declared above. There are no weight updates during collection.

The Docker image must already exist locally, be referenced by its immutable image
ID, and satisfy pinned Diana's controller entry contract:
`node /usr/lib/node_modules/opencode-ai/bin/opencode`. Native-only OpenCode builds
need an equivalent Node launcher in the image. No host execution fallback or
automatic image download is used. The model checkpoint and evaluator-private
files are not mounted into the tool container; only the fresh task workspace is.

## What is learned

Each native model call becomes one `TokenTurn` and one SFT row:

- Input: the provider's actual prompt token IDs, including earlier model turns
  and tool/environment observations. All these tokens receive loss mask zero.
- Target: the provider's actual generated token IDs, **including the model's
  tool-call syntax and arguments**, before OpenAI tool parsing. These receive
  loss mask one.
- There is no answer re-tokenization and no replacement of missing tokens.
- Previous model actions are supervised on their original row only, not again
  when repeated in a later row's context.

The adapter requests non-streaming native completions from the owned backend and
projects the same completion to OpenAI SSE for the CLI. This avoids reconstructing
tokens from a text stream. IDs/counts, model identity, finish reason, call/result
identity, and append-only conversation history are checked. JSON argument
whitespace may change in transit; parsed actions may not.

An interrupted request, missing IDs, truncated completion, context reset,
compaction, changed action, or unmatched tool result fails the trajectory. Such a
failure is not silently replaced or converted into a successful training row.
This conservative first version does not support attachments, externally supplied
sandboxes, persistent cross-task memory, model routing, compaction, or GRPO.
This checkpoint-service path emits no behavior log-probabilities and cannot
satisfy the GRPO data contract. The separate [live GRPO adapter](opencode_grpo.md)
reuses the same OpenCode execution with the trainer's synchronized token client.

## Evidence and reproduction

Normal model-optimization history retains source batches, the frozen selection,
selected native-token data, training request/config, checkpoint identities,
training receipt and promotion/replay records. Diana also preserves
`native_training_calls.json` with actual public provider requests and native
responses in its private execution artifacts. These raw traces remain outside
optimizer-visible feedback. Stored checkpoint references still require the
checkpoint directories to be retained or exported.

Run the bounded integration test with already cached resources:

```bash
CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_opencode_sft.py \
  /absolute/new/run-directory \
  --model /absolute/cached/Qwen3-checkpoint \
  --inference-python /absolute/vllm012-env/bin/python \
  --controller-image sha256:FULL_IMAGE_ID
```

The test requests real tool use, selects successful whole trajectories, verifies
multi-turn response-only masks, performs two native SFT updates, checks actual
weight changes, evaluates baseline and candidate independently, and reruns the
candidate in a fresh process through linked Diana replay. A passing smoke is not
evidence of benchmark improvement. Missing resources are a test blocker, never a
reason to substitute canned responses or fabricated tool traces.

### Verified smoke (2026-09-09)

At implementation revision `f69911f`, with cached Qwen3-1.7B, vLLM 0.12.0 and
OpenCode 1.18.4 on one A800, the adapter completed real bash-tool sampling, success-only selection and
two Apollo/verl SFT updates. One selected trajectory supplied two rows: 50 native
output tokens supervised, 14,878 prompt/context tokens masked. Maximum absolute
parameter change was `2.288818359375e-05`. Baseline evaluation, candidate
evaluation and a fresh-process linked replay each contained two model calls.
Independent scoring tied, so the baseline was retained.

The final smoke initially failed at fresh-process replay because its working
directory contained an older source checkout shadowing the installed wheel.
The provenance guard correctly rejected the mismatch. Replay succeeded from an
isolated directory without retraining; the example now sets that working
directory explicitly and saves subprocess logs. This was a recovered integration
run, not an uninterrupted final-script pass or a benchmark improvement result.

A subsequent review moved the HTTP read timeout ahead of request/header parsing:
an idle connection or incomplete header can no longer hold teardown indefinitely.
Real loopback regressions reproduce both hangs before the fix and pass afterward.
This transport-only repair does not change sampling or trainer mathematics;
the GPU run above remains evidence for its recorded revision, not a new GPU rerun.

Canonical Diana cost fields can contain unavailable-value zero defaults. Use
native captured calls for this smoke's token/turn counts, not those defaults.

## Module ownership

- `integrations/diana/models/opencode.py`: checkpoint-capable Diana harness,
  configuration, task isolation and completed trajectory publication.
- `integrations/diana/serving/vllm_server.py`: owned offline inference process and cleanup.
- `integrations/diana/serving/token_capture.py`: native token validation, tool-result
  linkage, bounded local HTTP transport and CLI SSE projection.
- Existing `backends/verl/offline/sft_dataset.py`: response-only training rows.

No upstream submodule changes or trainer-core dependencies are needed in the
provider-neutral optimizer.

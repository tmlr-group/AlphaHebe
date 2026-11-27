> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Configurable SFT harness and trajectory selection

The first configurable path is SFT. It no longer implicitly chooses
`hebe_local_model`: callers must supply a `ModelHarnessConfig` and an explicit
`SFTSelection`. GRPO uses synchronized live-token Diana collection, optionally
through [OpenCode](opencode_grpo.md); it still rejects SFT selection policies.

```text
Configured Diana harness + training scorer
    → complete native-token sampling batch
    → whole-trajectory SFT selection
    → frozen selected dataset
    → Hebe / verl SFT
    → same configured harness, independent Diana promotion evaluation
```

## Configure the first version

These mappings can be loaded with `yaml.safe_load` and passed to the Python API.
They are not a new general-purpose training CLI or a claim that all named Diana
harnesses are already trainable.

```yaml
harness:
  name: hebe_local_model
  version: '1'
  config:
    system_prompt: Solve the task carefully.
  imports: []

data_selection:
  policy: success_only
  top_k_per_task: 2
  on_insufficient: fail
```

```python
import yaml
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.optimization.methods.model.sft.selection import SFTSelection

with open("sft.yaml") as stream:
    settings = yaml.safe_load(stream)
harness = ModelHarnessConfig(**settings["harness"])
selection = SFTSelection(**settings["data_selection"])

# Pass harness=harness to both VerlTrainingBackend and DianaModelEvaluator.
# Pass data_selection=selection to ModelTrainingRequest(algorithm="sft", ...).
# ModelOptimizationController.run(...) then samples, selects and trains automatically.
```

Hebe injects the immutable checkpoint, device confinement and sampling plan;
these cannot be overridden in `harness.config`. Other agent settings remain
Diana-native configuration. Explicit trusted plugin modules may be installed in
both the controller/evaluator and isolated trainer environments and listed in
`imports`. Their code identities are included in Diana execution provenance.
The controller refuses a different configured harness for training and promotion.
Promotion tasks/scoring remain separately bound and never feed selection.

## Selection rules

| Policy | Meaning |
| --- | --- |
| `all_valid` | Include every valid trajectory, even a zero-score or incorrect answer; explicit baseline only |
| `success_only` | Require `TrainingSample.success is True`, projected from Diana scorer `correct`, not agent metadata |
| `score_threshold` | Require finite `score_threshold`; include scores greater than or equal to it |

`top_k_per_task` optionally caps eligible trajectories by descending training score.
Ties use the original sample index, not completion order. Selected dataset order
is task ID then sample index. Any nonempty selected dataset can train, including
a single trajectory. An empty selection fails before training. Only
`on_insufficient: fail` is supported: no fallback, lower threshold, fabricated
samples, renumbering, automatic resampling or retries.

`min_selected_trajectories` has been removed; delete it from existing configurations.
Selected datasets and manifests now use v2. Existing v1 datasets must be explicitly
regenerated under the new selection rules rather than silently reused.

Validity is separate from quality: malformed tokens/masks, missing or mixed policy
identity, incomplete groups, partial trajectories, execution failures and invalid
scores are rejected before selection. The adapter requires native capture and
an explicitly complete trajectory; a timeout that Diana permits to score zero
is not automatically a trainable trajectory. A missing success signal is an
error for `success_only`, never inferred from a positive score. Any malformed
source batch fails the job; the first version does not salvage its other samples.

The first SFT path still requires samples from its bound base model. Teacher-model
distillation and independently supplied demonstration datasets are not introduced
by this selection API.

## Multi-turn behavior and current limits

Selection operates on **whole trajectories**. Every selected turn becomes one SFT
row with its original prompt and response tokens. Context, prior actions and tool
observations have zero loss mask in that row; only the current model response's
explicit response mask is supervised. A trajectory's failed intermediate action
is not silently deleted if the overall trajectory is selected. This is not
step-level quality weighting or credit assignment.

An external Diana harness must implement the `hebe_checkpoint_contract = "v1"`
class capability and consume the injected `checkpoint`, `device`, `hebe_sampling`
and `hebe_checkpoint_contract` configuration. It must actually load/attest that
checkpoint, honor independent sampling and capture **every** model call under
`metadata.hebe_training` with:

- `tokens_native: true`, `trajectory_complete: true`;
- exact `round_id`, `policy` and `sampling_plan`;
- ordered `turns` of prompt/response token IDs and response masks (plus native
  behavior logprobs when available).

The capability is checked in the isolated Diana worker before harness setup.
Plain OpenClaw/OpenCode evaluation traces do **not** acquire this capability by
configuration. Unsupported harnesses fail without silently switching to the local
model. Capability declarations are a trusted plugin contract, not a sandbox or
proof that arbitrary plugin code is honest. Each actual adapter still needs model
binding, token-capture and multi-turn execution tests.

`hebe_local_model` remains the shipped, verified single-turn checkpoint adapter.
The separate [OpenCode SFT adapter](opencode_sft.md) supplies checkpoint-bound
multi-turn tool execution; it has stricter runtime requirements and fails closed
on incomplete native capture. It does not make ordinary Diana traces trainable.
Neither adapter implements a second agent loop in AlphaHebe. The original
selection smoke below uses the single-turn adapter; the separate OpenCode example
tests real multi-turn sampling, updates and replay. OpenClaw training and broad
production-harness coverage remain unverified.

## Durable selection history

Successful SFT jobs retain the following private files:

- `source-batch.json`: complete original batch with unchanged identities.
- `selection.json`: versioned selection configuration, source/scorer digests,
  per-trajectory content digest, score, success, acceptance and reason.
- `batch.json`: frozen SFT dataset containing its source and recomputable decision
  manifest. Only accepted samples are exposed to the native dataset loader.
- `receipt.json`: checksums of the retained source, selection, training dataset,
  job/configuration and native results, linked to the resulting checkpoint versions.

For insufficient selection, source and decision files remain and the job fails
before the trainer is launched. No candidate or promotion is fabricated. An
invalid/missing required signal instead fails validation; its error and source
(when available) remain in the private job directory.

Loading a frozen dataset recomputes the manifest and refuses mismatches. Native
SFT requires that dataset plus its authorized file SHA256: raw sampling batches
can no longer bypass selection. Do not modify or discard the retained files if
you need to reproduce the data choice. Public history stores digests/counts, not
raw trajectories, gold labels or scorer rationale.

This first trainer uses all selected turns as one update batch. Its row count must
divide by `micro_batch_size`; otherwise it fails explicitly without dropping rows.
For arbitrary selected counts, `micro_batch_size=1` is the compatible baseline.

Schema changes: new jobs/receipts use v2, model evaluation bindings use v2, and
sampling batches emit v2 (explicit optional success); v1 batches remain readable
with absent success. Old raw-batch SFT requests must explicitly create a selected
dataset. Old evaluation bindings are not silently relabeled for replay.

## Verification commands

```bash
# Real local model + Diana sampling/scoring, top-k selection and native SFT rows;
# no GPU or weight updates, no model download or paid service.
python examples/model_opt_methods/verify_selection.py /absolute/new/selection-smoke

# Full GPU lifecycle: explicitly selects local harness and all_valid + top-k=1.
CUDA_VISIBLE_DEVICES=0 python examples/model_opt_methods/verify_lifecycle.py sft /absolute/new/sft-run
```

The baseline training environments and checkpoint inspection/export/replay APIs
are documented in [model_learning.md](model_learning.md). CI completion is not an
acceptance gate; report the actual checks run for this revision separately from
the older implementation's numerical evidence.

### Initial revision verification (2026-09-09)

- Full local regression: 505 passed, zero skips; Ruff check/format and wheel build passed.
- Clean noneditable wheel: 85 contract/controller/configuration tests passed;
  core selection and configuration import without Diana, Apollo, torch, Ray or verl.
- Real CPU smoke: Diana sampled six trajectories, top-1-per-task selected two,
  frozen dataset reloaded as two native SFT rows with exact token/mask agreement.
- Constructed multi-turn tests preserve complete selected trajectories and mask
  environment observations; they are not a real OpenClaw/OpenCode integration test.
- After A800 connectivity was restored, the current implementation at
  `c41ea764be12a29db77c9bdb2bf660ff59379ef9` passed the real SFT GPU lifecycle:
  four Diana samples → two selected trajectories → two native SFT updates.
  Native loss changed from 2.35243845 to 2.27517748; maximum actual parameter
  change was 0.0020013582. The trained candidate exported/reloaded and its linked
  Diana evaluation replayed in fresh processes. Independent comparison tied and
  correctly retained the baseline; no held-out quality improvement is claimed.
- Local and A800 installed code digests agree:
  `e8fe7435386d900ba0dd449e68a279ad14ae75192efae11d420de30d72e8c208`.
  The private run directory is named `sft-selection-01` in the existing isolated
  learning test workspace. The earlier connection failures launched no GPU jobs.
- Current-code GRPO regression also passed in `grpo-selection-regression-01`:
  two sampling/update rounds with complete groups, exact native advantages and
  token masks, maximum actual parameter change 0.0020013554. Independently loaded
  checkpoint logprob errors were 0.00200558 and 0.00294852 across the two rounds.
  Export/reload and linked Diana replay passed in fresh processes; independent
  evaluation tied and retained the baseline. This does not establish multi-turn
  external-harness training support or benchmark quality improvement.

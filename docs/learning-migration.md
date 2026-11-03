# Apollo Learning migration into AlphaHebe

## Outcome and source identities

AlphaHebe owns model-parameter learning alongside artifact optimization. Its SFT,
GRPO, offline DPO and Megatron entry points should run without installing
AlphaApollo. Existing provider-neutral model requests, checkpoint identities,
sampling contracts and durable search results keep their current owners.

This first migration starts from AlphaHebe commit
`66fe30b438db418130d63aca3e227a5847192d6b` and inventories AlphaApollo Learning at
`b7d7644a37f0ff5abf43b062ac1a0321311287f7`. Hebe's previous optional Apollo backend
was pinned to `d0fe2ce8af12833c8026bb035e4aaa995efc4d79`. The underlying verl pin is
unchanged: `1876b06d0a3e4e71e06230be10af14492ca8a75b`. This is an ownership migration,
not an engine upgrade or a numerical training experiment.

The source Learning inventory contains 82 tracked files: 73 Python modules,
five YAML configurations, three JSON resources and one README. Its 25 test
modules and training-owned preference-data producers also constrain the move.
Migration follows actual responsibilities rather than reproducing that tree.

## Placement and contracts

| Responsibility | Canonical Hebe owner | Input and output |
| --- | --- | --- |
| Training policy and bounded model search | `search/model/training.py` | Existing `ModelTrainingRequest` to `ModelTrainingResult` through `ModelTrainer` |
| Token-native sampling and SFT selection | `search/model/sampling.py`, `selection.py` | Verified policy-bound samples and complete groups; no backend imports |
| Model content, tokenizer and template identity | `artifacts/model/` | Relocatable, checksummed checkpoint manifests |
| Native SFT/GRPO/DPO integration | `integrations/verl/` | Explicit requests/configs and token rows to native optimizer updates and checkpoints |
| Offline paired data and frozen-reference cache | `integrations/verl/` | Preference records and explicit reference-model/tokenizer identity to verified paired batches |
| Pretraining and Megatron/HF conversion | `integrations/megatron/` | Explicit corpus/model configuration to native checkpoints and HF exports |
| Target sampling, tool execution, grouping and scoring | Existing `integrations/diana/` | Protected evaluator inputs to authorized token-native training feedback |
| Training engine source | `third_party/verl` | The same pinned engine, independently of Apollo's checkout |

The current `ModelTrainingRequest` intentionally continues to describe sampled
SFT/GRPO jobs. DPO preference pairs and pretraining corpora have different
semantics; their native configuration entry points must not pretend to accept a
`SamplingPlan`. A future search frontend can implement the existing trainer port
with an explicit request contract rather than accepting an ignored algorithm.

Core search/artifact/control imports remain usable without Apollo, Torch, Ray,
verl or Megatron. Heavy dependencies belong only to their optional runtime.
There is no second `learning` hierarchy duplicating model-search contracts.

## Migration sequence

1. Record this plan before changing implementation. Inspect existing consumers,
   persisted provider identities, configuration loaders, dynamic import paths,
   wheel resources, tests and related work.
2. Move the isolated Apollo integration to `integrations/verl`, including jobs,
   receipts, checkpoint export, LoRA, router replay and all active callers.
   Rename the backend to `VerlTrainingBackend`. Internal paths move together;
   forwarding packages are not added for this unreleased internal migration.
3. Replace Apollo-only dependencies at their real boundaries:
   - the Hebe task runner inherits verl's task-runner registration directly;
   - SFT delegates to the native verl trainer using Hebe-owned configuration;
   - Hebe owns the trajectory-step trainer extension and pure token-row adapter;
   - synchronized native weight publication has an explicit small record;
     generation and scoring continue through Diana, with no Apollo agent loop.
4. Migrate offline DPO, paired dataset/collator and reference-cache producer as
   one unit, including their tests and dynamic dataset/configuration paths.
5. Migrate the independent Megatron pretrain subtree, its component registries,
   HF modeling assets, converters, examples and tests. It remains verl-free.
6. Own verl directly at the same pin. Change provenance verification to attest
   the actual imported engine and Hebe implementation, including result-affecting
   YAML/JSON resources. Preserve distinct content and live-publication identities.
7. Update examples, launchers, docs, installation guidance, package data and
   boundary guards. Test the built wheel in a fresh environment outside the
   checkout and run focused then full local checks.

## Compatibility and state

- Preserve unchanged request/receipt/checkpoint record shapes and their existing
  schema versions. A shape change needs a deliberate version and reader policy.
- The backend provider changes from `alphaapollo` to `verl`. New search bindings
  must not silently reuse old provider-bound jobs or histories.
- Preserve native loss/advantage behavior, row ordering, masks, real behavior
  log probabilities, group identity, update/synchronization ordering and checkpoint
  publication. No synthetic completion, missing likelihood or silent truncation.
- Preserve deadline, process-group, cancellation, cleanup, output isolation and
  existing job ownership. Failed or interrupted dispatch is not a free retry.
- New configurations require caller-owned paths rather than benchmark-specific
  datasets, model names, machine paths or environment assumptions.
- Keep the Diana pin unchanged. Do not copy, patch or replace its evaluator or
  target-runtime implementations as part of this migration.

## Explicit source disposition

| Apollo source capability | First-version disposition |
| --- | --- |
| SFT native dispatch and GRPO trainer extension | Hebe-owned verl integration and existing Diana sampling adapter |
| Tensor row assembly, metrics, reward/penalty helpers needed by trainer | Move the actually consumed implementation, preserving numerical semantics |
| Offline DPO and training-owned preference/reference data | Move together with their producer/consumer tests |
| `off_policy/pretrain` | Move to the independent Megatron integration |
| Apollo native Reasoning collector, environment providers and observability adapters | Remain Apollo-side; Diana already owns these responsibilities in Hebe |
| Apollo durable inference-archive reader and Common schema adapters | Remain Apollo-side; do not duplicate foreign archive schemas in Hebe core |
| Apollo HF-only on-policy server/runner path | Inventory and document separately; wiring an additional Hebe inference engine is a subsequent migration step, not an implicit replacement of the current tested vLLM path |
| Empty extension placeholders | Do not copy unused ownership placeholders |

The source Apollo package is retained in this first version so existing Apollo
users can migrate deliberately. Removing source APIs requires a separate cutover
after their remaining callers and deployed jobs are accounted for.

Standalone HF conversion and admission to the current model-search trainer are
different contracts. In particular, CausalMLP exports carry custom modeling code
and `auto_map`; the existing verified SFT/GRPO checkpoint loader rejects such
code. Those exports require a separately validated model-loader/rollout adapter.
The migration preserves that boundary rather than weakening checkpoint checks.

## First-version behavior corrections

- Native recipes override inherited model/data defaults with `null` and require
  explicit inputs. OmegaConf's `???` merge did not clear inherited defaults.
- DPO reference metadata v3 binds actual local checkpoint content or an explicit
  immutable remote revision. Validated v2 caches must be rebuilt. Reference
  generation publishes the exact data snapshot used for its likelihoods.
- Invalid nonfinite or mistyped DPO objective settings fail before distributed
  runtime allocation; finite-input numerical behavior is retained.
- The Megatron mapping CLI has a separate executable owner to prevent duplicate
  registration when run with `python -m`. Converter APIs accept caller paths and
  honor declared floating precision while retaining nonfloating buffers.
- The old ignored training `--converter` option is removed. The unsupported
  HF-to-Megatron warm-start hook is rejected before model allocation; native
  Megatron checkpoint continuation remains owned by its `--load` interface.

## Acceptance evidence

- No production Hebe module imports AlphaApollo or resolves its old config tree.
- Core imports actively reject optional trainer packages without losing ordinary
  optimization/evaluation functionality.
- Ported pure/CPU tests cover tensor masks, finite likelihoods, complete groups,
  publication/weight synchronization, objective and registry contracts, malformed
  inputs and failure/cancellation paths where those tests can run locally.
- Existing request, receipt, model-search, checkpoint, selection, sampling and
  durable-history tests continue to pass.
- Wheel contents include all referenced YAML/JSON/modeling resources. Clean
  installation and CLI/config introspection work outside the source tree.
- Repository lint, formatting, compilation and the complete local test suite
  run on the final implementation. Missing optional integrations are reported.
- Independent review traces changed contracts through actual consumers.
- GPU SFT/GRPO/DPO/pretraining numerical parity and performance are separate
  validation work; historical source GPU results are not relabeled as migration
  evidence. No GPU experiment or paid model/provider call is launched here.

## Reproducible mock usability checks

From the repository root, with the optional CPU contract-test dependencies
installed, run:

```bash
python -m pytest -q -ra \
  tests/integrations/verl/test_mock_job_lifecycle.py \
  tests/integrations/verl/test_mock_grpo_runtime.py \
  tests/integrations/verl/test_mock_off_policy_runtime.py \
  tests/integrations/megatron/test_mock_pretrain_runtime.py
```

These constructed fixtures keep request/configuration validation, datasets,
token masks, native fit and advantage/loss wiring, checkpoint identities,
receipts and failure handling real. GPU/model compute, native allocation and
distributed/RPC transport are explicit doubles. The public job tests launch real
private child processes, reload changed CPU checkpoints, check environment
scrubbing and reject tampered receipts/artifacts. The full GRPO composition uses
Diana's actual public-task projection and scorer for two mock update rounds.

SFT's isolated launcher/worker path is tested for failure and timeout cleanup;
the upstream `run_sft` function's in-process exception path does not itself
guarantee process-group destruction. These tests do not add an embedded trainer
recovery contract. Synthetic metrics and updates are marked as mock fixtures,
not real training quality, CUDA parity or multi-process DDP evidence. Imports,
registries and environment patches are scoped and restored after each case.

## Related work

The prior Hebe training capability is PR #4, with native-harness work in PR #20
and router replay in PR #43. Existing open PR #49 concerns Diana/Pi budgets,
provenance and result APIs; retain those current interfaces and the Diana pin.
The Apollo verl V0 adaptation was merged in Apollo PR #588. Repository-scoped
open/closed issue and PR searches found no existing whole-Learning ownership
migration. This implementation follows the user's migration request directly;
no additional issue is needed for the local first version.

Full-suite validation exposed the same removed `analysis.io` imports on the
unmodified Hebe base and an existing mismatch between the Diana gitlink
`3ed0e057` and packaged declaration `4f5481e8`. This branch reuses published Hebe
API-repair commit `8a0b4cc` from PR #49, which does not alter Diana, and aligns the
Hebe declaration with its existing gitlink. The separate PR #49 runtime/pin
upgrade is not included. A regression compares the packaged declaration to the
recorded gitlink; all strict clean-source and exact-version guards remain active.

## HF rollout ownership follow-up

The independent HF rollout path now uses Core's optional
`alphacore.inference.huggingface.HFServerActor` for model loading, token batching
and synchronized weight loading. Hebe owns `HFReplica`, `HFServerAdapter`,
`HFRolloutWorker` and `HFTaskRunner` under `integrations.verl`, including native
verl placement, collective weight-push ordering and training configuration.
The callable `hf_training.run_hf_training(config)` has API version 1 and checks
the actual pinned verl source before allocating training resources. A different
provider registered under the same `hf` key is rejected. Core owns the Hydra
launcher; Hebe supplies `integrations.verl.configs/hf_grpo.yaml`. Existing
consumed defaults, the historical tracking-project label and `AA_*` environment
overrides remain available. Unused Apollo-specific reward fields are omitted.

This explicit HF route preserves the former native single-turn GRPO path; it
does not change the verified model-search checkpoint loader's custom-code
admission rules or replace its tested vLLM route. Existing Apollo module/class
forwarders are a consumer migration concern, not a second training owner.

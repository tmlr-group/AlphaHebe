# AlphaHebe documentation

Start with the [system flows](../README.md#how-it-fits-together) for
[harness optimization](../README.md#optimize-a-harness) or
[model training](../README.md#train-a-model). This index follows an
improvement run from route selection through measurement, promotion, and
recovery.

[Start](#install-and-run) · [Optimize](#text-skill-workflow-and-source-optimization) · [Train](#model-training-and-evaluation) · [History](#evidence-promotion-and-recovery) · [Develop](#integrate-develop-and-migrate) · [Evidence](#validation-and-historical-records)

Guides live in `guides/`, architecture and ownership in `architecture/`, and
route matrices and option ledgers in [reference/](reference/README.md).
`development/` contains engineering runbooks and implementation ledgers;
`migrations/` records path/API transitions. Validation evidence and older
snapshots stay under `validation/` and `archive/` with their recorded identities.

## Install and run

| Goal | Guide |
| --- | --- |
| Install the required wheels and provider extras | [Installation](guides/installation.md), [package profiles](reference/package-profiles/README.md), [artifact distribution](development/artifact-distribution.md), [provider provenance](development/package-provenance.md) |
| Validate an example with no model work | [Quickstart](guides/quickstart.md), [example catalog](../examples/README.md) |
| Compile a unified baseline configuration and inspect the effective route | [Baseline configuration](guides/baseline-migration.md), [method presets](../tests/fixtures/legacy_examples/method_templates/), [route inventory](reference/baseline-capability-matrix.md) |
| Run or reproduce an earlier experiment arm | [Baseline experiments](guides/baselines.md), [arm presets](../tests/fixtures/legacy_examples/comparison_recipes/), [benchmark requirements](guides/benchmarks.md) |
| Choose model endpoints and runtime limits | [Shared runtime presets](guides/shared-runtime-presets.md) and [independent configuration owners](guides/baseline-migration.md#independent-configuration-owners) |
| Submit a fixed recipe, numeric job or adaptive campaign | [Improvement service](guides/improvement-service.md), [agent-driven optimization](guides/agent-driven-optimization.md) |

Before running a real experiment, identify the target artifact, mutation
permissions, evaluator, search workload and promotion workload. Verify the
effective plan and required local assets. Native model, process, container and
training profiles have different requirements.

## Text, skill, workflow and source optimization

### Choose a method

| Need | Reference |
| --- | --- |
| Configure GEPA reflection, budget and candidate selection | [GEPA configuration](guides/gepa-configuration.md), [GEPA + ComBEE](guides/gepa_combee.md), [Circle Packing protocol](guides/gepa_combee_circle_packing_protocol.md) |
| Use TextGrad or SkillOpt on a bounded native prompt task | [Baseline configuration and limits](guides/baseline-migration.md), [TextGrad/SkillOpt Mac evidence](validation/textgrad-skillopt-native-macos.md) |
| Replace one allowed source entry point with Meta-Harness | [Meta-Harness configuration](guides/meta-harness-configuration.md), [native Meta-Harness smoke](guides/native-meta-smoke.md) |
| Edit supported workflow configuration with AFlow | [Route inventory](reference/baseline-capability-matrix.md), [native AFlow smoke](guides/native-aflow-smoke.md) |
| Let an agent diagnose and choose bounded edits | [Agent-driven optimization](guides/agent-driven-optimization.md), [strategy features](guides/strategy-features.md), [text edit policy](guides/text-edit-policy.md) |

### Bind a target

- [Native harness](guides/native-harness.md) describes Pi and DeepSeek execution
  through the pinned AlphaDiana provider, including trusted process and Podman profiles.
- [OpenCode setup](guides/baseline-migration.md#opencode-runtime-and-image-migration)
  covers runtime selection and image migration for its supported routes.
- [Pi prompt and skill recipes](guides/pi-native-program-recipes.md) and
  [Pi source recipes](guides/pi-source-program-recipes.md) specify candidate
  scope, target bindings, inputs and execution constraints.
- [Target workspace](architecture/target-workspace.md) describes pinned source,
  mutable paths, read-only inputs and the separate measurement boundary.
- [Repeated classification](guides/repeated-classification.md) covers the
  classification-specific measurement and comparison path.

## Model training and evaluation

| Workload | Read |
| --- | --- |
| Select trajectories and train SFT | [SFT selection](guides/sft_selection.md), [OpenCode SFT](guides/opencode_sft.md), [standalone SFT acceptance](development/standalone-sft-acceptance.md) |
| Train on authorized AlphaApollo trajectories scored by AlphaDiana | [Training export example](https://example.invalid/private-reference) |
| Run native on-policy training | [Model learning](guides/model_learning.md), [OpenCode GRPO](guides/opencode_grpo.md), [CoDaPO](guides/codapo.md) |
| Run offline DPO | [Prepared pairs and reference-cache controls](guides/baseline-migration.md#offline-dpo-batch-and-cache-controls) |
| Use RewardFlow or OPD | [RewardFlow / OPD](guides/rewardflow-opd.md), [training rationale](guides/training-rationale.md) |
| Use the separate single-device Apple Silicon backend | [Apple Silicon SFT](guides/model_learning.md#apple-silicon-sft) |
| Diagnose a model change and compare it before promotion | [Diagnosed model optimization](guides/diagnosed-model-optimization.md), [model lifecycle acceptance](development/model-lifecycle-acceptance.md) |

AlphaHebe owns algorithm and checkpoint update semantics. The workload's evaluator
owns measurements. Training data selection, runtime sampling, checkpoint
publication and protected evaluation each have their own recorded inputs.

## Evidence, promotion and recovery

- [Diagnosis](guides/diagnosis.md), [diagnosed changes](guides/diagnosed-changes.md)
  and [measurement agent](guides/measurement-agent.md) cover how to propose a
  testable repair from allowed evidence.
- [Optimization modules](architecture/optimization-modules.md) defines the
  handoffs between diagnosis, mutation, acceptance and search.
- [Candidate history](architecture/version-history.md) and
  [durable runs](architecture/durable_runs.md) describe records, lineage and
  restore/replay operations. The durable-run page retains earlier provider examples.
- [Optimizer recovery](../alphahebe/optimization/methods/agent/README.md) addresses tool and
  measurement receipts, session continuation and the limits of replay.
- [Improvement service](guides/improvement-service.md) gives the application
  entry points for reading, exporting, restoring and reconciling. Inspect
  incomplete or uncertain operations through these records before dispatching again.

## Integrate, develop and migrate

The [lifecycle-bound strategy skills design](architecture/lifecycle-strategy-skills.md)
and [five-method adoption plan](architecture/five-method-adoption-plan.md) preserve
the proposed decomposition and original single-problem qualification protocol.
They describe the historical baseline recorded in PR #79; use the
[issue 80 method-step ledger](development/issue-80-method-steps.md) for delivered
implementation and issue #148 for the current closeout scope. These design
documents do not establish completed implementation or confirmed improvement.

| Change | Read |
| --- | --- |
| Find the source owner and wheel resources | [Runtime ownership](architecture/ownership.md), [module map](../alphahebe/README.md), [integration directory](../alphahebe/integrations/README.md) |
| Integrate AlphaDiana evaluation or native capture | [Offline evaluator and sampling runbook](guides/native-diana-evaluator.md), [provider integration](guides/integration.md), [AlphaDiana contract](architecture/diana-integration-contract.md), [package provenance](development/package-provenance.md) |
| Integrate Pi transport or Apollo tools | [Pi SDK bridge](../alphahebe/integrations/pi/README.md), [SkyDiscover Apollo + Pi](../examples/skydiscover_math_optimization/PROTOCOLS.md#apollo--pi-setting-for-the-matched-runner) |
| Select a source, installed or platform check | [Development](development/README.md), [test map](../tests/README.md), [process smoke guide](development/process-smoke-guide.md), [acceptance profiles](../tests/profiles/README.md) |
| Update old imports, methods or recipes | [AlphaHebe 0.2 migration](migrations/canonical-only-0.2.md), [repository layout](migrations/repository-layout.md), [method migration](migrations/method-migration.md), [learning migration](migrations/learning-migration.md) |

## Validation and historical records

- [Validation receipts](validation/README.md) index specific engineering
  checks and effect comparisons by workload. Match the exact package, target,
  platform and protocol before citing an outcome.
- The [issue 69 ledger](development/issue-69-baseline.md), [issue 80 method
  steps](development/issue-80-method-steps.md) and
  [native Mac budgets](validation/native-macos-budget-validation.md) record earlier
  implementation and qualification increments.
- [Archive](archive/README.md) indexes the pre-layout README, older design and
  model handoff. The [earlier AlphaApollo integration architecture](architecture/architecture.md)
  is a historical snapshot. Use the runtime ownership map for current packages.

# Runtime and repository ownership

The dependency direction is methods and workflows toward neutral artifact,
search, control, evidence and run records, with external execution behind selected
integration/backend ports. Core provides mechanisms, Diana owns evaluation and
native capture, and Apollo can provide tools for the matched Pi benchmark or
completed native trajectories through an explicitly selected receiving adapter.
The [public interface index](public-interfaces.md) lists provider and consumer
entry points.

| Runtime owner | Responsibility | Boundary and migration |
| --- | --- | --- |
| `artifacts/` | Immutable material, bounded mutation and lineage | Structured materializers live in `artifacts.structured` |
| `runs/` | Transactional histories, durable job reservations, receipts and read/reconciliation | Existing records remain readable; changed executable identities refuse continuation |
| `optimization.lifecycle` | Shared RSI feedback, proposal, evaluation, selection/promotion and verified continuation | Initialization composes in workflows; retained records stay in runs |
| `optimization.methods.agent` | Skill-guided harness/model decisions and bounded phase sessions | Uses lifecycle contracts and tools; provider sessions remain in integrations |
| `lifecycle.contracts.improvement` and `lifecycle.admission` | Plans, observation/capability schemas, admission and accounting | Canonical contract modules; old `improver` paths removed |
| `lifecycle.contracts.runtime` | Neutral runtime/tool/result protocols | Existing public objects remain identical |
| `workflows.fixed` | Declarative recipe configuration, dispatch and execution | Canonical command `python -m alphahebe.workflows.fixed`; task composers live in `fixed.tasks` |
| `workflows.improvement`, `optimize_anything` | Generic adaptive decisions and bounded frontend composition | State and trial authorities remain with their existing owners |
| `workflows.numeric` | Admitted numeric objective, jobs, capability projection and campaign composition | `objective`, `jobs`, `adaptive` and `campaign` share this owner; private worker/publication code stays beneath `_internal` |
| `optimization.methods.text` | Concrete TextGrad, GEPA/ComBEE, SkillOpt, Meta-Harness and AFlow algorithms | Old top-level method imports removed |
| `optimization.methods.model` | DPO objective/pair semantics, SFT selection and GRPO advantage/evidence rules | SFT selection and GRPO rules have one canonical owner |
| `backends.verl` | Native training execution and trainer/data adapters | `runtime`, `on_policy`, `offline`, `rollouts`, `checkpoints` and `engines` group distinct responsibilities |
| `backends.megatron`, `backends.huggingface` | Independent pretraining/conversion and the admitted Apple Silicon SFT path | Example plugins live under `tests/fixtures/legacy_examples/model_opt_methods/megatron` |
| `integrations.providers`, `bindings`, `improver` | Model transports, artifact adapters and improvement transports | Provider credentials, artifact mutation and campaign state have separate owners |
| `integrations.diana` | Selected evaluation/native capture adapters and Hebe batch projection | Trusted pin, file anchor and worker equality remain mandatory |
| `integrations.apollo` | Completed native trajectories projected onto Hebe's existing training batch | Lazy public API v1 adapter; no Apollo sampler, trainer or task recipes |
| `integrations.diana.runtime` | Evaluator envelopes, worker isolation, provenance and replay | Root pin and anchor are the trusted provider resources |
| `integrations.diana.harnesses` | Source, prompt and Pi artifact execution | Registered agent names and evidence formats retain their contracts |
| `integrations.diana.optimization` | Existing method composition, feedback and diagnosis | Text optimization algorithms remain under `optimization.methods.text` |
| `integrations.diana.models` | Checkpoint-bound evaluation and native harness selection | Runtime adapters implement the checkpoint contract |
| `integrations.diana.training` | Native capture and trainer-owned sampling adapters, including Self-HPO's Diana sampler | Self-HPO phase and training-receipt logic remains in `optimization.methods.model.self_hpo` |
| `integrations.diana.serving` | Owned model endpoints, token capture and vLLM runtime adapters | Imported explicitly by the selected checkpoint or training profile |
| `integrations.diana.benchmarks` | ALE and EvoX submission and public-feedback adapters | Experiment rules and task lists live with the examples |
| [Matched harness optimization examples](../../examples/skydiscover_math_optimization/) | ALE-Bench and SkyDiscover experiment rules, settings and entry points | The optional SkyDiscover Apollo tool profile runs the approved provider in an isolated interpreter |
| `integrations.pi` | SDK transport and target identity | No workflow or evaluator ownership in the target-identity helper |
| `api` | Lazy versioned application operations | Core CLI resolves API v1; facade owns no duplicate state |

The callable helper in `_internal.bindings` resolves only declared module/file
references, preserving source byte checks and arbitrary external factory lookup.
It does not rewrite removed module references. A package move is not
permission to resume a run bound to another implementation.

Use explicit resource packages for installed recipes. The verl backend owns
the off-policy and Hugging Face rollout training entry points and packages its
recipes in `alphahebe.backends.verl.configs`. Megatron converter resources live
in their declared package. The wheel also includes the Pi bridge and lockfile,
skills, Diana pin and anchor, and licenses.
Source-only examples, baseline presets and validation scripts are indexed
separately; moving code does not imply those assets are installed applications.

For the qualified dense Qwen GDN profile, `backends.verl.engines.qwen_gdn` owns the
actor's differentiable normalization, effective FP32 dtype checks and engine registration.
`backends.verl.checkpoints.lora_checkpoint` owns the FP32 FSDP2 adapter-only HF export; it
filters frozen parameters before the collective gather.
`integrations.diana.serving.gdn_precision` owns the selected vLLM packed-decode worker.
`integrations.diana.serving.fp32_gdn` and `serving.fp32_lora` own the explicit FP32 serving adapters.
`integrations.diana._internal.native_config` owns the admitted prefetch/prefill
resource settings shared by the training launcher and owned checkpoint server.

## Repository navigation

- [Installation](../guides/installation.md) selects independent wheel profiles; distribution
  descriptors live in [package profiles](../reference/package-profiles/README.md),
  separately from product `alphahebe/artifacts/`.
- [Development](../development/README.md) and [tests](../../tests/README.md) describe
  source, child-process and final installed validation.
- [Examples](../../examples/README.md) distinguish constructed walkthroughs,
  actual numeric jobs and optional provider/trainer paths.
- [Workflow composition](../../alphahebe/workflows/README.md),
  [integration boundaries](../../alphahebe/integrations/README.md) and
  [training backends](../../alphahebe/backends/README.md) index their internal owners.
- [Baseline presets](../../tests/fixtures/legacy_examples/comparison_recipes) retain their inputs and existing
  `scripts/run_baseline.py` entry; do not rewrite them as new acceptance evidence.
- [Documentation index](../README.md) separates current guides, migration records
  and historical receipts. [Issue-69 contracts](issue-69-contracts.md) and its
  [ledger](../development/issue-69-baseline.md) describe remaining stage gates.

No empty setup framework is introduced. Existing scripts keep their names and
roles; shared development skills remain exact Core forwards. Existing external
The optional pinned verl runtime is [installed independently](../guides/verl-installation.md).
`third_party/` retains source attribution and licenses; no source gitlink is required.

## Final source organization

Tests are classified under `unit`, `contracts` and `integration`, with shared
fixtures outside the product. Examples follow the same workflow/method/provider
responsibilities. The [complete path inventory](../migrations/repository-layout.json)
records the preceding moves. The [0.2 migration](../migrations/canonical-only-0.2.md)
removes the old public facades explicitly.
Development stand-ins now live in `tests/fixtures/legacy_examples/workflows/fixtures.py`; no business
compatibility packages remain in the product tree.

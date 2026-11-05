# Runtime and repository ownership

The dependency direction is methods and workflows toward neutral artifact,
search, control, evidence and run records, with external execution behind selected
integration/backend ports. Core provides mechanisms; Diana owns evaluation truth
and native capture; Apollo owns its separately versioned native runtime.

| Runtime owner | Responsibility | Supported compatibility surface |
| --- | --- | --- |
| `artifacts/` | Immutable material, bounded mutation and lineage | `integrations.structured` keeps exact exported objects |
| `runs/` | Transactional histories, durable job reservations, receipts and read/reconciliation | Existing records remain readable; changed executable identities refuse continuation |
| `control.improvement` | Plans, observation/capability schemas, admission and accounting | Exact `improver.contracts`, `serialization`, `tools` module aliases |
| `search.decision` | Neutral runtime/tool/result protocols | Existing public objects remain identical |
| `workflows.fixed` | Declarative recipe compilation and fixed execution | Exact `pipeline` leaf aliases and legacy command forwarding |
| `workflows.improvement`, `campaign` | Adaptive decision orchestration and numeric composition | Exact `improver.session` alias |
| `workflows.jobs`, `adaptive` | Real owned numeric job adapter and measured capability projection | No fabricated training continuation or second job database |
| `text_opt_methods/` | Concrete TextGrad, GEPA/ComBEE, SkillOpt, Meta-Harness and AFlow algorithms | Existing `methods` paths resolve to the same implementations |
| `model_opt_methods/` | DPO objective/pair semantics, SFT selection and GRPO advantage/evidence rules | Supported model-search/training leaves retain exact identity |
| `backends.verl`, `backends.megatron` | Optional native allocation, trainer/data execution, export and conversion | Historical integration leaves and `-m` forwards remain supported |
| `integrations.diana` | Selected evaluation/native capture adapters and Hebe batch projection | Trusted pin, file anchor and worker equality remain mandatory |
| `integrations.apollo` | Optional Apollo native API v1 consumer | Separate from Diana capture and evaluation |
| `integrations.pi` | SDK transport and target identity | No workflow or evaluator ownership in the target-identity helper |
| `improvement_service.api` | Lazy versioned application operations | Core CLI resolves API v1; facade owns no duplicate state |

The fixed callable helper in `_internal.bindings` recognizes only the eight
explicitly relocated built-in source owners. It preserves declared references,
source byte checks and arbitrary external factory lookup. A package move is not
permission to resume a run bound to another implementation.

Use explicit resource packages rather than deriving paths from an implementation
module's `__file__`: verl recipes remain in `alphahebe.integrations.verl.configs`,
Apollo-native recipes in `alphahebe.integrations.apollo.on_policy.configs`, and
Megatron converter resources in the declared canonical package. Pi bridge/lock,
skills, Diana pin/anchor, native recipes and license files remain wheel data.
Source-only examples, baseline presets and validation scripts are indexed
separately; moving code does not imply those assets are installed applications.

## Repository navigation

- [Installation](../../INSTALL.md) selects independent wheel profiles; distribution
  manifests under `artifacts/` are distinct from product `alphahebe/artifacts/`.
- [Development](../../DEVELOPMENT.md) and [tests](../../tests/README.md) describe
  source, child-process and final installed validation.
- [Examples](../../examples/README.md) distinguish constructed walkthroughs,
  actual numeric jobs and optional provider/trainer paths.
- [Baseline presets](../../configs/baselines) retain their inputs and existing
  `scripts/run_baseline.py` entry; do not rewrite them as new acceptance evidence.
- [Documentation index](../README.md) separates current guides, migration records
  and historical receipts. [Issue-69 contracts](issue-69-contracts.md) and its
  [ledger](../development/issue-69-baseline.md) describe remaining stage gates.

No empty setup framework is introduced. Existing scripts keep their names and
roles; shared development skills remain exact Core forwards. Existing external
`third_party/verl` is preserved, while no first-party source gitlink is needed.

## Final source organization

Tests are classified under `unit`, `contracts` and `integration`, with shared
fixtures outside the product. Examples follow the same workflow/method/provider
responsibilities. The [complete path inventory](../migrations/repository-layout.json)
records every move and the intentionally retained historical public facades.
Development stand-ins now live in `examples/workflows/fixtures.py`; no business
implementation remains in the compatibility packages.

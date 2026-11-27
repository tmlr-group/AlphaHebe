# AlphaHebe module map

Hebe turns authorized execution evidence into bounded artifact or model updates.
Core supplies shared mechanisms; Diana supplies evaluation and native capture.
Ordinary optimization does not require Apollo. A matched SkyDiscover example can
select Apollo as a separate tool provider.

| Directory | Responsibility |
| --- | --- |
| [artifacts/](artifacts/) | Immutable material, proposals, bounded mutations and lineage; specialized prompt, workflow and checkpoint contracts. |
| [control/](control/) | Candidate evaluation, evidence recording, promotion and recovery; `improvement/` owns bounded multi-turn contracts. |
| [evidence/](evidence/) | Immutable execution/search observations, diagnosis and declared repair checks. |
| [search/](search/README.md) | Shared compute/trial budgets and scoring, with `prompt/` and `model/` ports. |
| [optimizer/](optimizer/README.md) | Agent sessions and bounded diagnosis, mutation, acceptance and search decisions. |
| [text_opt_methods/](text_opt_methods/) | TextGrad, GEPA/ComBEE, SkillOpt, Meta-Harness and AFlow algorithms. |
| [model_opt_methods/](model_opt_methods/) | Model-method semantics, data contracts and Self-HPO phases. |
| [backends/](backends/README.md) | Framework-owned training execution, jobs and checkpoint export. |
| [integrations/](integrations/README.md) | Provider transports, artifact bindings, Diana evaluation and Pi adapters. |
| [workflows/](workflows/README.md) | Fixed recipe composition, generic improvement decisions and the admitted numeric capability. |
| [runs/](runs/) | Durable histories, reservations, receipts, inspection, export and restoration; `_storage/` isolates SQLite/blob details. |
| [experiments/](experiments/) | Frozen baseline specifications and unified arm dispatch. Benchmark task catalogs stay with the examples. |
| [skills/](skills/) | Packaged optimizer instructions, declared strategy bindings and exact resource hashes. |
| [improvement_service/](improvement_service/) | Lazy versioned operations over the existing workflow, history and training owners. |
| [_internal/](_internal/) | Private shared mechanics, including immutable values, JSON encoding and explicit factory resolution. |

Start with the [ownership map](../docs/architecture/ownership.md) for handoffs,
[installation profiles](../docs/guides/installation.md) for dependencies, and the
[test map](../tests/README.md) for validation. Task-specific rules, demonstration
clients and developer diagnostics are indexed under [examples](../examples/README.md).

The [workflow index](workflows/README.md) separates framework composition from
`fixed/tasks/` adapters and `numeric/` policy. The [Diana index](integrations/diana/README.md)
separates execution, harnesses, optimization, models, training, serving and
benchmark protocol adapters. `DianaHarnessSampler` belongs to
`integrations/diana/training/self_hpo.py`; Self-HPO phase and receipt logic stays
with `model_opt_methods/self_hpo/`.

Use declared canonical Python factories and installed resource packages.
Historical records remain inspectable; source-bound continuation requires the
original implementation and environment. See [migration guidance](../docs/migrations/canonical-only-0.2.md).

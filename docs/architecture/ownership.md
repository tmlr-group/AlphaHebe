# RSI lifecycle and responsibilities

| Repository | Owns |
| --- | --- |
| Hebe | Artifact/model optimization, training semantics, selection, promotion and history |
| Core | Shared mechanisms and command frontends |
| Diana | Benchmark evaluation and scoring |
| Apollo | Task solving |

Only the selected operation's providers are loaded.

## Lifecycle

Bind the objective, artifact, evaluator, editable scope and budgets; then
**collect feedback → diagnose → propose → measure → select**.
Promotion uses independent evidence. Continuation reconciles durable receipts
before dispatching more work.

| Owner | Responsibility |
| --- | --- |
| `alphahebe.artifacts` | Immutable material, codecs, model/source identities and lineage |
| `alphahebe.optimization.lifecycle` | Feedback/contracts, admission, budgets, proposal, evaluation, selection and continuation |
| `alphahebe.optimization.methods.text` | Concrete text/workflow/source method implementations |
| `alphahebe.optimization.methods.model` | Training algorithms, token/data and advantage semantics |
| `alphahebe.optimization.methods.agent` | Skill-guided harness/model decisions and bounded sessions |
| `alphahebe.optimization.skills` | Runtime instruction resources with content identities |
| `alphahebe.workflows` | Fixed/adaptive/numeric compositions and unified baseline dispatch |
| `alphahebe.runs` | Durable versions, jobs, receipts, histories and recovery authority |
| `alphahebe.integrations` | Explicit external provider, harness and artifact boundaries |
| `alphahebe.backends` | Optional training engines and checkpoint handling |
| `alphahebe.api` | Lazy versioned application operations for frontends |

## Skills and boundaries

Runtime skills guide decisions but grant no extra authority or budget. `.agents`
skills guide development. Native algorithms and agent-selected features remain
distinct. Shared private primitives belong in `_internal`; target imports stay
at integration boundaries.

Fixed-solution evolution changes solution artifacts while keeping Pi fixed. Its
optional Apollo tool provider is separate from training trajectory projection and
harness optimization.

## Source layout

`examples/` holds shell recipes; `scripts/run_baseline.py` compiles and dispatches
them. Tests are grouped into unit, contract and integration profiles. Migration
JSON files support layout consumers, not historical design guidance.

See [artifact history](version-history.md), [execution boundaries](public-interfaces.md)
and [development](../development/README.md).

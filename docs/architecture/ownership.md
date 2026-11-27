# RSI lifecycle and repository responsibilities

Hebe owns artifact/model improvement, budgeted search, training semantics,
selection, promotion, lineage and durable history. Core provides shared
mechanisms and command frontends; Diana owns benchmark evaluation and scoring;
Apollo owns task solving. Selecting one operation loads only its required
providers.

## Improvement lifecycle

Initialization composes an objective, artifact, evaluation contract, allowed
changes and budgets. Feedback informs diagnosis and proposal. Admitted proposals
are materialized and measured. Selection chooses from measured candidates;
independent promotion uses its own evidence. Continuation resolves durable
receipts before dispatching further work.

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

Shared private primitives live in `_internal`; generic optimization must not
import a target project simply to reach one. Backend installation and runtime
provider admission remain separate from algorithm imports.

## Skills and decisions

Runtime skills guide the agent's decisions; they do not grant execution rights or
change budgets. Developer skills under `.agents` guide contributions and are
separate from those runtime resources. Native algorithms remain concrete methods,
even when an agent can choose similar lifecycle features.

## Source layout

`examples/` holds method shell launchers. `scripts/run_baseline.py` compiles and
dispatches their embedded recipes; environment variables and explicit overrides
select deployment and settings. Tests are grouped by unit,
contract and integration responsibility; optional/native tests retain explicit
prerequisites. The three retained directory-mapping JSON files are machine
compatibility metadata used by source-layout tests, not a historical design guide.

Read [artifact history](version-history.md), [execution boundaries](public-interfaces.md)
and [development](../development/README.md) for the corresponding contracts.

Fixed-solution evolution keeps the Pi harness unchanged and selects solution
artifacts through the existing scorer. Its optional Apollo tool provider runs
in a separately measured wheel environment. This is distinct from Apollo
trajectory projection for training and from harness optimization.

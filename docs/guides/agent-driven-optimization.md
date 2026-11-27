# Agent decisions, diagnosis and mutation

The agent route lets a bounded session inspect evidence, diagnose behavior,
propose a candidate, request measurement and choose a measured search result.
It is separate from the native GEPA, TextGrad, SkillOpt, Meta-Harness and AFlow
loops. See [text methods](text-optimization.md) for those implementations.

## Three responsibilities

| Component | Role |
| --- | --- |
| Runtime skills in `alphahebe.optimization.skills` | Instructions for diagnosis, parent/task selection, mutation and acceptance |
| Agent drivers in `alphahebe.optimization.methods.agent` | Bounded sessions, conversations and permitted decisions |
| `alphahebe.optimization.lifecycle` | Contracts, admission, budgets, candidate registration, evaluation and selection |

`runs` owns durable history; providers own external execution. Developer skills
under `.agents` are contribution guidance and are not runtime prompts. Runtime
skill text is loaded as a package resource and bound by digest; changing it changes
the experiment's instruction identity.

## Decision sequence

1. Measure the baseline with the bound evaluator.
2. Read the allowed candidate, state and search evidence.
3. Record a diagnosis tied to concrete observations and a falsifiable hypothesis.
4. Propose a complete artifact within the caller's editable scope.
5. Request independent measurement; compare measured candidates.
6. Continue within the admitted budget or finish with a measured search result.

The tools include `read_state`, `read_candidate`, `read_evidence`,
`record_diagnosis`, `propose_candidate`, `evaluate_candidate`,
`compare_candidates` and `finish`. Where multiple caller-authorized strategies
are supplied, `select_strategy` records the exact choice and reason. These tools
do not grant arbitrary shell access, extra budget or protected evaluator data.

Keep observations, hypotheses and proposed repairs distinct. Use authorized
[training rationale](training-rationale.md) only in search feedback, never as
hidden target input. A failure, timeout, malformed proposal, valid low score and
unknown external outcome are different states.

## Strategy and edit boundaries

Configure supported [strategy features](strategy-features.md) explicitly rather
than treating a method name as a bag of implicit defaults. Parent selection,
ordered batches, component scope, merge choices and acceptance checks have
separate owners. Keep population, task/evaluator identity and budgets fixed for a
comparison. [Text-edit policy](text-edit-policy.md) constrains mutations and
separates measured quality from repair correctness.

`finish` requests a search result; it is not a deployment or an independent
promotion. An integration smoke needs a distinct, actually evaluated proposal.
Returning an evaluated baseline alone does not demonstrate the mutation path.
A complete search may correctly retain its baseline if proposals do not improve.

## Recovery

Save phase sessions, skill identities and durable tool receipts. Resume only with
compatible code, configuration and provider bindings. Reconcile interrupted
external work before deciding whether to retry; never replace a pending receipt
with a guessed success. See [history and recovery](history-and-recovery.md).

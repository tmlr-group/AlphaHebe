# Agent-driven optimization

A bounded agent session diagnoses behavior, proposes artifacts and selects measured
search results. Use [text methods](text-optimization.md) for native algorithm loops.

## Responsibilities

| Component | Role |
| --- | --- |
| Runtime skills in `alphahebe.optimization.skills` | Instructions for diagnosis, parent/task selection, mutation and acceptance |
| Agent drivers in `alphahebe.optimization.methods.agent` | Bounded sessions, conversations and permitted decisions |
| `alphahebe.optimization.lifecycle` | Contracts, admission, budgets, candidate registration, evaluation and selection |

`runs` owns durable history; providers execute external work. Runtime skill text
is content-bound package data. Developer skills under `.agents` guide contributions.

## Decision sequence

1. Measure the baseline.
2. Read allowed state, candidates and search evidence.
3. Record an evidence-based diagnosis and testable hypothesis.
4. Propose a complete artifact within the editable scope.
5. Measure and compare candidates.
6. Continue within budget or finish with a measured search result.

Tools: `read_state`, `read_candidate`, `read_evidence`, `record_diagnosis`,
`propose_candidate`, `evaluate_candidate`, `compare_candidates`, `finish`.
`select_strategy` records a choice among caller-authorized strategies.
These tools grant neither extra budget nor protected evaluator access.

## Configuration and results

Configure [strategy features](strategy-features.md) and [edit policy](text-edit-policy.md)
explicitly. Keep task/evaluator identity, population and budgets fixed for comparisons.
[Training rationale](training-rationale.md) belongs only in authorized search feedback.

`finish` selects a search result, not deployment or independent promotion.
Retaining the baseline can be correct, but testing the mutation path requires a
distinct evaluated proposal. Distinguish timeouts, malformed proposals, valid low
scores and unknown external outcomes.

## Recovery

Save sessions, skill identities and durable receipts. Resume with compatible
code, configuration and providers; reconcile interrupted effects before retrying.
See [history and recovery](history-and-recovery.md).

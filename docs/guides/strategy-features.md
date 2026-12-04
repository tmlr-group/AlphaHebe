# Module-owned optimization features

The runtime selects capabilities, not named methods. Configuration compiles to
immutable diagnosis, mutation, acceptance and search features before any model
or evaluator call. Every iteration records its effective feature combination.

| Owner | Configurable feature | Runtime consumer |
| --- | --- | --- |
| Diagnosis | Component-target declarations; bounded evidence paging. | Diagnosis tool grants, evidence views and proposal alignment. |
| Mutation | All-component or round-robin construction scope; cursor rotation; caller proposal instructions. | Component selection, candidate construction and optimizer guidance. |
| Acceptance | Output-check assessment; number of paired extra training tasks. | Check declarations/assessment and preservation measurements. |
| Search | Agent or coverage parent selection; complete/epoch-shuffled/seeded-shuffle batches; frontier reduction; strict-improvement or exploration admission; lineage merge scheduling. | Search preflight, sampling, population eligibility, paired admission and merges. |

Revision policy, score composition, task bindings and final promotion retain
their existing authorities. Features do not grant new files, data, model calls,
credentials or evaluation access. Diagnosis records hypotheses; mutation submits
artifacts; acceptance returns measured observations; search applies decisions.

## Interface and choices

`WorkflowFeatures` owns the four immutable module configurations. Search and
mutation combinations can be declared as named, caller-authorized choices.
`select_strategy(strategy_id, reason)` selects one of those exact choices, never
accepts arbitrary feature values. A single choice is active immediately; multiple
choices require selection after baseline measurement. A measured repair boundary
can change the choice while preserving the original parent, batch, component
scope, diagnosis and checks. No change can reroll the pending comparison.

`begin_iteration` uses coverage-selected parents;
`begin_parent_iteration(parent_id)` uses an agent-selected accepted parent.
Both schedule the same controlled iteration lifecycle. Reflection, merge and
budget/perfect-batch results retain explicit distinct result states. Final
promotion is outside optimizer tools.

## Composition constraints

- Batch sampling and frontier reduction remain fixed across authorized choices:
  RNG/sampler continuity cannot change at a strategy boundary.
- Lineage merge scheduling requires coverage parent selection, strict-improvement
  reflection admission and a mutable file artifact. Merge measurements must match
  or beat both prescribed parents. Sequential revision ranking forbids merges.
- Required repair scoring needs enabled output checks; enabled extra scoring
  needs actual extra training tasks and the existing evidence capabilities.
- Disabling component declarations conflicts with a supplied component map.
- Evidence paging and extra audits require ordered batches. Complete-envelope
  search keeps all-component mutation, reduced coverage frontier and no merges.
- Unsupported feature combinations and conflicting configuration authorities
  fail before optimizer/backend construction. Model checkpoint search retains
  its fixed recipe/check/promotion contract and rejects workflow-only features.

## Configuration and identity

Use explicit feature declarations. Compatibility inputs `search.method` and
Python `method`/`gepa_config` expand once at the entry boundary and cannot be
combined with explicit features. Auto compatibility uses an epoch sampler and
reduced frontier; direct agent-parent compatibility uses a seeded-shuffle sampler.

Coverage/sampler/merge helpers require their optional pinned backend.
Agent-parent seeded search works without it. Recovery requires exact feature,
tool, implementation and measurement identities; different model instructions
do not guarantee equivalent stochastic results.

## Example and concrete Python contract

```yaml
strategies:
  diagnosis:
    component_targets: true
    evidence_page_size: 4
    evidence_page_char_budget: 20000
    evidence_page_shrink_fraction: 0.2
    evidence_page_shrink_after: 2
    evidence_page_grow_after: 5
  mutation: {component_selection: all, rotate_cursor: false}
  acceptance: {output_checks: true, extra_size: 12}
  search:
    parent_selection: agent
    batch_sampling: epoch-shuffled
    frontier_reduction: true
    admission: strict-improvement
    merge: false
```

`parse_features(mapping) -> WorkflowFeatures` compiles strict records.
`AgentWorkflowOptimizer(features=..., batch_config=BatchSearchConfig(...))`
validates the resolved task/component/scoring contract before dispatch. Each
choice contains search/mutation overrides of the declared module defaults.
Evidence pages start at the configured example count, then shrink only after
consecutive deterministic JSON payloads exceed the character budget and grow
only after consecutive low-load pages. The controller state is retained in the
search record so resume replay reaches the same page boundaries.
The registered optimization skill tells the model to read the effective choice,
including caller mutation instructions, rather than a named algorithm mode.

State/history records effective features and strategy IDs; paired comparisons
report `policy_would_accept`. Workflow run identity is v9 and pipeline
configuration identity is v2. Resume requires those identities and the recorded
source/runtime bindings. Search preserves task/component order for merge replay,
valid ancestor-sampling weights for signed objectives and the configured
frontier-reduction setting.

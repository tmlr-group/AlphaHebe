# Search

Search methods propose artifacts; revision policy controls continuation; task
scoring defines how measured artifacts are compared. These configurations do not
grant mutation, evaluation, or protected promotion access.

## Module ownership

- `revisions.py`: same-iteration continuation, revision inheritance, and complete
  chain selection. `RevisionSearchConfig` remains the existing public entrypoint.
- `scoring.py`: objective direction, explicit normalization and weighted measured
  components. `ScoringConfig` is the task-score authority for new configurations.
- The optimizer owns execution, immutable artifacts, fixed comparison tasks,
  diagnosis evidence, audit receipts, history, and replay.

## Configuring a task independently of its method

```python
from alphahebe.optimization.lifecycle.revisions import RevisionSearchConfig
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig

optimizer = AgentWorkflowOptimizer(
    # Method, session, artifact adapter, and authorized ordered batches...
    search_config=RevisionSearchConfig("sequential-repair", max_revisions=10),
    scoring_config=ScoringConfig(quality_direction="minimize"),
)
```

This configuration ranks raw numeric quality, runs the draft and all ten
revisions, and permits a single training task. It needs neither binary agreement,
declared output repair checks, nor extra training tasks. Quality is unbounded by
default. Bounds, when declared, normalize quality to [0,1]; minimizing reverses
that utility. Raw evaluator measurements are retained, not relabeled or negated.
Ordered full selection, frontier ranking, and admission honor the same direction.

`BatchSearchConfig` owns ordered task IDs, reflection size and iteration limits.
`WorkflowFeatures` owns module-specific policy. `parent_selection: agent` and
`batch_sampling: seeded-shuffle` need no optional backend; coverage parent
selection, epoch sampling or lineage merges bind the fixed optional helpers.
The legacy Python constructor is expanded at the entry boundary; search never
dispatches on a method name. See [feature contracts](../../../../docs/guides/strategy-features.md).

Each additional score component is an explicit capability:

- `repair_weight > 0`: requires declared repair checks and complete measured
  check outcomes. Missing or unverified checks are errors, not repair success.
- `extra_mode="accuracy"`: requires actual binary agreement for every paired
  extra occurrence and ranks candidate accuracy.
- `extra_mode="net-improvement"`: requires actual binary agreement and ranks
  (wrong-to-right minus right-to-wrong) / extra occurrences.
- `extra_mode="quality"`: ranks measured numeric extra-task quality.
- `extra_mode="quality-improvement"`: ranks numeric extra improvement against
  the original parent. These numeric modes do not require agreement fields.
- `extra_mode="none"`: no extra scoring capability; its weight must be zero.

Numeric extra scores use the declared quality direction. For a weighted composite,
declare `quality_bounds` for quality and `extra_quality_bounds` for numeric extra
quality, so unlike units are not mixed implicitly. Component weights must be
nonnegative with a positive finite sum. Disabled components are reported as absent,
not measured zero. An enabled extra mode requires configured extra audit tasks,
even when its explicit weight is zero (the measurements remain reported).

```python
scoring_config=ScoringConfig(
    quality_bounds=(0.0, 1.0),
    quality_weight=2.0,
    repair_weight=1.0,
    extra_weight=1.0,
    extra_mode="accuracy",
)
```

## Revision and comparison protocols

- `sequential-repair`: draft plus exactly `max_revisions` revisions, even after
  checks pass. Each revision inherits the latest measured artifact while retaining
  original diagnosis, comparison parent, tasks, and declarations. Rank the entire
  measured chain only after it completes; an earlier candidate can win. The
  original parent wins ties. Configured scoring overrides method admission for
  that chain; it does not override the final independent promotion comparison.
- `repair-until-pass`: stop on passed checks or reject unresolved checks when the
  revision budget ends. Existing `max_repair_attempts` selects this mode.
- `feedback-only`: report checks without requiring revisions; unresolved evidence
  stays unresolved. This remains the existing default.

Sequential ranking requires ordered batches and `use_merge=False`. Repair checks
and extra tasks are required only when their score capabilities are enabled.
Explicit scoring outside ordered mode, unsupported combinations, and competing
configuration authorities fail before execution.

The original reflection measurement and first extra-parent measurement are frozen
for the complete chain. Every candidate is measured on the same ordered tasks;
extra audits retain both parent and candidate evidence references. Parent evidence
and parent composite score are recorded with the pending step. Tool receipts and
trial journals reconstruct them during interrupted replay without rerunning a
stochastic parent merely to produce a new comparison baseline. This is a frozen
reference protocol, not a claim that one sample proves stability. Additional
sampling and independent final verification remain caller-owned policies.

## Existing callers and recovery

Existing `RevisionSearchConfig(score_weights=..., quality_bounds=...,
extra_score_mode=...)` delegates to `ScoringConfig`, retaining mandatory repair
and extra evidence for the original legacy composite. Its equal-weight default
and binary net-improvement semantics are preserved. Use explicit `scoring_config`
for quality-only or numeric tasks; do not combine it with nondefault legacy score
settings. Likewise, `max_repair_attempts` and explicit `search_config` cannot both
be supplied.

Task scoring and objective direction are bound into optimizer identity. Revision
identity is `alphahebe.revision-search.v4`; scoring is `alphahebe.scoring.v1`.
Older journals cannot silently replay under a new comparison protocol. Existing
archived runs are unchanged. Only the winning chain artifact receives full
selection evaluation; protected final selection and promotion remain separate.

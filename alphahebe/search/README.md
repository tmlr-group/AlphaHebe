# Search

Search configuration is separate from the optimization method Skill. A method
organizes proposals; a revision strategy controls continuation and final ranking
within an iteration. Composite search explicitly overrides minibatch admission.
Neither grants additional artifact mutation or evaluation access.

## Same-iteration revision strategies

`revisions.py` owns strategy configuration, continuation, scoring and chain ranking.
The optimizer still owns execution, immutable artifact identities, history,
checkpoint replay, diagnosis checks, and extra-task audits. This is the first
extracted strategy boundary, not a second optimizer or a new population store.

```python
from alphahebe.search.revisions import RevisionSearchConfig

optimizer = AgentWorkflowOptimizer(
    # Existing method, session, adapter, objective, and evaluation settings...
    search_config=RevisionSearchConfig(
        strategy="sequential-repair",
        max_revisions=10,
    ),
)
```

- `sequential-repair`: initial draft plus exactly `max_revisions` revisions.
  Run **every** configured revision, even if an intermediate version fixes all
  declared problems. Each revision inherits the latest measured artifact. Original diagnosis,
  comparison parent, diagnostic tasks and extra audit tasks remain fixed through
  the existing optimizer contracts. Retain all versions until final ranking;
  the winner can be an earlier version, not necessarily the last. No hard veto
  is applied merely because some repairs remain or extra tasks got worse.
  The parent wins ties; absent strict composite improvement, keep the parent.
- `repair-until-pass`: existing strict strategy, stopping on passed checks or
  rejecting after the revision budget. Existing max_repair_attempts uses this mode.
- `feedback-only`: record acceptance/audit feedback without requiring revisions.
  Unresolved checks stay explicitly unresolved. This is the existing default.

Composite score = weighted mean of normalized batch quality, declared repair
pass fraction, and (extra wrong-to-right minus right-to-wrong)/extra occurrences.
Default `score_weights=(1,1,1)` gives equal weight. `quality_bounds=(0,1)` binds
the evaluator's known score range; other tasks explicitly configure their bounds.
Net extra change can be negative. This score is not Accuracy or Balanced Accuracy.
Only the winning artifact gets the existing full-selection evaluation; final
selection/promotion remain separate. This is a Hebe search strategy, not native
GEPA admission equivalence. It requires ordered batches, declared repair checks,
extra audit tasks, and `use_merge=False`; unsupported configurations fail early.
Extra-task feedback must explicitly supply binary `agreement` outcomes; missing
or non-binary outcomes cannot be inferred from arbitrary numerical rewards.

The existing `max_repair_attempts` argument resolves into this configuration;
supplying both arguments is an error. No method-selection rule is added. The
strategy and budget are bound into run identity; older optimizer checkpoints
cannot silently resume under the new identity schema. Existing frozen runs and
their archived code are unchanged. New strategies belong at this boundary and
must define measured eligibility, inheritance, termination, and replay semantics.

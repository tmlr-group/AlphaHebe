# Evidence-based repair acceptance

Repair acceptance checks whether a diagnosis's observable promise materialized.
By default it only supplies feedback: it does not change the objective, GEPA's
batch admission, parent selection, merge rules, or final promotion. To require
bounded revision before admission across the supported harness methods, set
`AgentWorkflowOptimizer(max_repair_attempts=1)` and follow
[unified candidate acceptance](unified-candidate-acceptance.md). These checks are
not causal proof or proof of stable accuracy.

## Protocol

1. Read authorized training evidence and record a diagnosis.
2. Before proposing, call `record_repair_checks` with that diagnosis ID and checks
   containing `evidence_id`, `kind` (`repair` or `preserve`), `path` (string keys;
   list indices are strings), and the expected JSON value.
3. Propose an artifact and evaluate it through the existing method tools.
4. Read `repair_acceptance` in the result and `repair_feedback` in `read_state`.
   `read_repair_evidence` reads one retained training observation by candidate ID
   and zero-based `occurrence_index`, including unsuccessful proposals.
5. For unmet expectations or regressions, return to diagnosis, revise the
   hypothesis, and propose a new candidate if the active method permits it and
   budget remains. Do not rerun the same candidate or reroll a GEPA parent.

For a classification adapter exposing `agreement`, a declared repair can expect
`1.0` at `["agreement"]`. A particular repeated execution can instead expect an
output at `["executions", "0", "prediction"]`. These fields are adapter data,
not framework-specific business rules. Exact JSON equality is used; no semantic
judge is silently called. Natural-language promises must be translated into
observable checks; arbitrary free-text `validation_plan` is not executable.

## Status and boundaries

- `passed`: every declared check passed in this measurement.
- `unfulfilled`: repair expectations failed; no repair expectation passed.
- `partial`: some repair expectations passed and others failed.
- `regressed`: a preservation expectation failed.
- `unverified`: no checks were declared, observations are missing/incomplete, or
  public inputs are no longer comparable. It never means success.

Preservation expectations must match a parent observation, not an invented
baseline. References must belong to the diagnosis. Each check is bound to task
identity and occurrence ordinal so repeated task IDs do not collapse. The
candidate's artifact digest is recorded with the result. Expectations cannot be
edited after their diagnosis has been used for a proposal.

Classic GEPA checks only the independently executed paired **training** batch.
Selection and merge measurements cannot provide examples to this feature. The
legacy complete-envelope mode checks the explicitly authorized training
projection. Gold/input fields cannot themselves be used as successful output
checks. The executor never receives the checks or training supervision.

Unresolved feedback persists in candidate history and is visible in subsequent
state reads. With the default revision allowance of zero, it does not force
rejected candidates into the parent pool, add
observations to future batches, run an automatic retry loop, or allocate extra
evaluations. Every revised artifact is a normal new candidate under the original
budgets. When a future authorized batch lacks a case, its promise remains
unresolved. Tests use constructed evaluator fixtures; live-model quality and
stability still require a newly authorized experiment.

## Extra training preservation audit

For the ordered-search-batch GEPA/auto protocol, configure
`GEPASearchConfig(..., preservation_batch_size=12)`. The default is zero to keep
existing experiments unchanged. This applies to both GEPA and Meta-Harness
reflection steps in the shared protocol, not selection/merge steps or the legacy
full-envelope mode.

After the normal paired admission measurement, AlphaHebe independently executes
both parent and proposal on up to 12 *other training tasks*. Tasks are selected
with a separate seeded RNG; native GEPA parent/batch/merge draws are untouched.
If fewer training tasks remain, all remaining tasks are checked; if none remain,
the result explicitly says `not_run`. Selection/validation labels never enter
this audit, even if selection task IDs overlap training IDs.

The returned `preservation_audit` reports lower/higher/unchanged per-task scores
and incomplete/noncomparable evidence. With an adapter exposing `agreement`, it
also counts parent agreement=1 becoming agreement<1. Missing public input or
changed input is unverified, never a confirmed loss. Individual outputs and
training reasons are available through `read_preservation_evidence`; summaries
remain in `read_state` and both measurements persist in the journal.

The additional executions consume two existing evaluator batch calls (up to 24
extra full task executions with one execution per task). Budget is reserved
before starting a step. With the default revision allowance of zero, these are
**feedback only**. With bounded revision enabled, confirmed losses or unverified
observations defer admission until the allowed revision is independently evaluated.
When that allowance is exhausted and checks remain unmet, Hebe rejects the
candidate regardless of its method score. Feedback-only mode remains explicit
through `max_repair_attempts=0`.
They never alter selection scores or replace the algorithm-selected parent. Ordinary
execution failures stop the controlled run rather than appearing as successful
measurements. The diagnosis Skill requires reviewing losses and explaining
substantive rule deletions, but this is not automatic semantic certification.

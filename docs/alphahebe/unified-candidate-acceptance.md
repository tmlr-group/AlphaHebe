# Hebe-owned candidate acceptance and bounded revision

Set `AgentWorkflowOptimizer(max_repair_attempts=1)` to require one revision when
declared training checks remain unmet or paired extra training observations show
correct-to-incorrect changes or non-comparable evidence. The default `0` preserves
feedback-only behavior. This is Hebe orchestration, not a change to native GEPA.

The shared workflow applies to both GEPA and Meta-Harness, including complete
envelope and ordered-batch search. Other optimizer entry points are not integrated
and must not claim this guarantee.

1. Execute target using public inputs, then join authorized training supervision.
2. Diagnose actual errors; declare observable repair and preservation checks.
3. Use the selected method to propose an allowlisted artifact.
4. Execute it; retain method score, repair results and paired extra observations.
5. If revision is required, defer admission and prevent method switching, a new
   iteration, unrelated proposals or final selection. Detailed evidence remains
   available through the existing repair and preservation tools.
6. `revise_candidate` submits a genuinely new artifact with a rationale. It keeps
   the original comparison parent, selected component scope, checks and training
   batch. The original artifact remains recorded but cannot be selected.
7. Execute the new artifact independently. Never attach old scores to changed code.
8. Once the bounded revision allowance is exhausted, reject an artifact with
   unresolved checks or preservation losses, even if the method score improves.
   Retain its measured results and failure evidence for later diagnosis. Only an
   artifact whose checks pass is released to the method score rule.
9. Select on the authorized selection population, freeze the artifact and perform
   final validation. Validation targets and rationale never enter repair feedback.

In ordered-batch mode, revisions remain inside the original iteration and each
revision reserves a candidate batch plus two extra paired audit calls if enabled.
Full selection executes only after release and method admission. Budget exhaustion
must not silently release a candidate that still requires a revision. Extra audits
compare with the original parent, not the failed intermediate candidate.

The strict policy uses `training-output-checks-v2-strict` in experiment identity.
Old journals cannot resume under it. The explicit default `max_repair_attempts=0`
remains feedback-only; a positive allowance enables both bounded revision and
rejection on exhaustion. An undeclared check is not an unmet repair promise.
Historical reports and failed artifacts remain untouched. These
checks are measured outcomes, not guarantees against execution variability or
overfitting; require general-rule revisions rather than task-specific answers.

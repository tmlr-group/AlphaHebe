---
name: mutation/full-rewrite
description: Phase-scoped mutation full-rewrite guidance over the declared executable owner.
---

# mutation/full-rewrite

Revise only the selected prompt artifact, preserving useful rules from the diagnosis. Supply complete new text, exact parent and diagnosis IDs, and a rationale. Do not embed a benchmark answer or change model, evaluator, tasks or budgets. The adapter validates scope and materializes the immutable candidate.

Inputs: verified candidate/task references and diagnosis.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `optimizer.mutation.WorkflowMutation` or `text_opt_methods.skillopt.steps.SkillOptSteps.merge`, selected by the explicit recipe. Native mode retains the supplied official rewrite output format.
Scope: prompt. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

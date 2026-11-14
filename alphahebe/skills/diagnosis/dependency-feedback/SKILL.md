---
name: diagnosis/dependency-feedback
description: Phase-scoped diagnosis dependency-feedback guidance over the declared executable owner.
---

# diagnosis/dependency-feedback

Attribute authorized feedback through the actual TextGrad prompt/question/response graph. Only the declared variable may change. Preserve aggregation/backward/TGD ordering; an ordinary critique without graph dependencies is not this strategy. Never substitute your own task answer for the target response.

Inputs: verified candidate/task references and forward_graph.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `text_opt_methods.textgrad.steps.TextGradSteps`.
Scope: prompt. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: textgrad==0.1.8. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

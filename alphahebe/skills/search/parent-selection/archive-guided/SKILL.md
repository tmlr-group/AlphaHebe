---
name: search/parent-selection/archive-guided
description: Phase-scoped search parent-selection archive-guided guidance over the declared executable owner.
---

# search/parent-selection/archive-guided

Select an eligible measured parent from the bounded frontier projection. Use source/history evidence only when authorized. Parent selection does not choose task sampling, admission or continuation. Preserve the sampler and remaining budget.

Inputs: verified candidate/task references and measured_frontier.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `optimizer.batched.BatchToolState`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

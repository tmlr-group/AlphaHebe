---
name: search/task-selection/seeded-shuffle
description: Phase-scoped search task-selection seeded-shuffle guidance over the declared executable owner.
---

# search/task-selection/seeded-shuffle

The existing seeded sampler owns ordered training occurrences independently of parent selection. Preserve the sampled batch for paired measurement, repair and recovery.

Inputs: verified candidate/task references and controller state.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `optimizer.batched.BatchToolState`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

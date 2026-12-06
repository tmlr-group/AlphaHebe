---
name: search/task-selection/epoch-shuffle
description: Phase-scoped search task-selection epoch-shuffle guidance over the declared executable owner.
---

# search/task-selection/epoch-shuffle

The official epoch sampler owns RNG and ordered occurrences, including repeats. Do not deduplicate, reorder or replace the current batch. Preserve identity across paired measurement and recovery.

Inputs: verified candidate/task references and controller state.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `optimizer.batched.BatchToolState`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: gepa@ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309, AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

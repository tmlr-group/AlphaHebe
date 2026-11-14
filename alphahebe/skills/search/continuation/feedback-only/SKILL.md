---
name: search/continuation/feedback-only
description: Phase-scoped search continuation feedback-only guidance over the declared executable owner.
---

# search/continuation/feedback-only

Configured checks are feedback; admission follows its selected numerical rule. No repair loop is granted. This is distinct from strict repair with a zero revision limit.

Inputs: verified candidate/task references and controller state.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `search.revisions.RevisionSearchConfig`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

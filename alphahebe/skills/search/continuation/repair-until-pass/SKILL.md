---
name: search/continuation/repair-until-pass
description: Phase-scoped search continuation repair-until-pass guidance over the declared executable owner.
---

# search/continuation/repair-until-pass

Continue the same outstanding candidate only while frozen checks require repair and the original budget permits it. Keep parent, ordered occurrences, diagnosis and checks. Zero revisions with unresolved strict checks means rejection.

Inputs: verified candidate/task references and frozen_checks.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `search.revisions.RevisionSearchConfig`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

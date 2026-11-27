---
name: search/continuation/sequential-repair
description: Phase-scoped search continuation sequential-repair guidance over the declared executable owner.
---

# search/continuation/sequential-repair

Complete the frozen revision chain, including revisions after passing checks. Preserve every measured version; code ranks them only after the complete chain. Later regression does not erase earlier measured versions.

Inputs: verified candidate/task references and frozen_checks.
Outputs: the current phase typed tool result or bounded handoff, without new authority.
State: owned by the existing controller/algorithm, never by this Markdown.
Binding: `search.revisions.RevisionSearchConfig`.
Scope: prompt, source, configuration. Unsupported phase/artifact combinations fail preflight.
Recovery: verified owner receipts only; uncertain effects block redispatch.
Sources: AlphaHebe@d8206ea:optimizer. Original explanatory guidance; no upstream source is copied.
Validation: packaged catalog, compatibility and phase tests. Scientific benefit is measured separately.

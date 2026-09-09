# AlphaHebe development

AlphaHebe owns optimization, artifact mutation, promotion control and durable
history. AlphaDiana provides harness execution and evaluation through the pinned
Git submodule at `alphadiana/` in the repository root.

- Keep target-specific imports at the integration boundary; core methods,
  artifacts, search, control, evidence and runs remain provider-neutral.
- Do not edit the AlphaDiana submodule or change its pin as an incidental fix.
  An upstream change needs explicit authority and a published upstream commit.
- Preserve protected evaluation boundaries, source-workspace isolation, artifact
  digests, lineage and replay identity.
- AlphaApollo is allowed only as an optional, isolated model-training backend.
  Core optimization and ordinary Diana evaluation must not require its imports.
  AlphaHebe decides sampling policy; AlphaDiana owns sampling and evaluation,
  including GRPO groups. Never replace this with Apollo's native agent rollout.
  Do not combine project names in module filenames.
- Put shared private primitives in `_internal/`; business logic belongs to its
  owning domain. Avoid compatibility shims for this unreleased internal migration.
- Run focused tests, then the full suite and `ruff check alphahebe tests` plus
  `ruff format --check alphahebe tests`. Report missing checks honestly.
- Check fresh installation and exact submodule provenance before claiming ready.
- Acceptance is based on actual self-tests of the final commit, including relevant
  integration and clean-install/runtime checks; GitHub CI completion is not a
  delivery gate. Report failures and skips honestly. Keep CI enabled and report
  its status separately; missing private-repository CI credentials do not waive
  local runtime or reproducibility validation.
- Preserve user changes and never force-push or rewrite existing history.

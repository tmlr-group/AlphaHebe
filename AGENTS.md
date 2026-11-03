# AlphaHebe development

## Development skills

Reuse the development skills in the pinned `alphadiana/.agents/skills/`:
`prepare-contribution`, `review-pr`, `write-clear-code`, and `review-fix-loop`.
Read the chosen `SKILL.md` and its required references before use. Resolve sibling
skills relative to that directory, while applying AlphaHebe's own instructions,
GitHub target, code contracts, and validation commands. If submodules are absent,
initialize the pinned Diana checkout before using these paths. Do not fall back
silently to `alphaapollo/.agents/skills/` or alter Diana as an incidental fix.

## Architecture and validation

AlphaHebe owns optimization, artifact mutation, promotion control and durable
history. AlphaDiana provides harness execution and evaluation through the pinned
Git submodule at `alphadiana/` in the repository root.

- Keep target-specific imports at the integration boundary; core methods,
  artifacts, search, control, evidence and runs remain provider-neutral.
- Do not edit the AlphaDiana submodule or change its pin as an incidental fix.
  An upstream change needs explicit authority and a published upstream commit.
- Preserve protected evaluation boundaries, source-workspace isolation, artifact
  digests, lineage and replay identity.
- Model-training engines belong to optional, isolated integrations (`verl`,
  `megatron`, and `apollo`). Only `integrations/apollo/runtime.py` may import
  `alphaapollo.native_runtime`, the versioned public execution port. Core
  optimization and ordinary Diana evaluation must not require these providers
  or trainer dependencies. AlphaHebe owns training algorithms and sampling
  policy. Diana-backed sampling/evaluation and Apollo-native episode training
  are separate optional paths; preserve each existing behavior and never replace
  one with the other during migration.
  Do not combine project names in module filenames.
- Put shared private primitives in `_internal/`; business logic belongs to its
  owning domain. Avoid compatibility shims for this unreleased internal migration.
- Run focused tests, then the full suite and `ruff check alphahebe tests
  examples scripts` plus `ruff format --check alphahebe tests examples
  scripts`. Report missing checks honestly.
- Check fresh installation and exact submodule provenance before claiming ready.
- Acceptance is based on actual self-tests of the final commit, including relevant
  integration and clean-install/runtime checks; GitHub CI completion is not a
  delivery gate. Report failures and skips honestly. Keep CI enabled and report
  its status separately; missing private-repository CI credentials do not waive
  local runtime or reproducibility validation.
- Preserve user changes and never force-push or rewrite existing history.

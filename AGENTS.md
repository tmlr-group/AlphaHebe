# AlphaHebe development

## Development skills

Use the seven shared development entry points in [SKILLS.md](SKILLS.md).
They forward to the exact AlphaCore bundle in `.agents/core-skills.json`.
Read the selected full workflow and required references while applying Hebe's
own instructions, GitHub target, contracts and validation commands. Loading
these development instructions does not install the Diana runtime or change its
reviewed pin. Runtime integration still requires its verified provenance.
This relocation does not adopt Apollo's policy in Hebe.

## Architecture and validation

AlphaHebe owns optimization, artifact mutation, promotion control and durable
history. AlphaDiana provides harness execution and evaluation through an optional,
independently installed package. The approved combination, packaged pin and trusted
file anchor bind the provider; no first-party source submodule is required.

- Keep target-specific imports at the integration boundary; core methods,
  artifacts, search, control, evidence and runs remain provider-neutral.
- Do not change the AlphaDiana pin or trusted anchor as an incidental fix.
  An upstream change needs explicit authority, a published upstream commit and
  reviewed matching artifacts. Keep provider imports on Diana's public ports.
- Preserve protected evaluation boundaries, source-workspace isolation, artifact
  digests, lineage and replay identity.
- Training algorithm and data semantics belong to `model_opt_methods`; optional
  framework engines belong to `backends/verl` and `backends/megatron`. Apollo
  provider adaptation remains in `integrations/apollo`. Only `integrations/apollo/runtime.py` may import
  `alphaapollo.native_runtime`, the versioned public execution port. Core
  optimization and ordinary Diana evaluation must not require these providers
  or trainer dependencies. AlphaHebe owns training algorithms and sampling
  policy. Diana-backed sampling/evaluation and Apollo-native episode training
  are separate optional paths; preserve each existing behavior and never replace
  one with the other during migration.
  Do not combine project names in module filenames.
- Put shared private primitives in `_internal/`; business logic belongs to its
  owning domain. Version 0.2 removes the old module trees and commands completely;
  do not restore forwarding files, import hooks or `sys.modules` aliases. Preserve
  stable wire formats and read historical Python pickles only in their original
  approved environment; never rewrite historical implementation identities.
- Run focused tests, then the full suite and `ruff check alphahebe tests
  examples scripts` plus `ruff format --check alphahebe tests examples
  scripts`. Report missing checks honestly.
- Check fresh independent-wheel installation and exact provider provenance before
  claiming ready; preserve source/wheel drift and worker-identity rejection.
- Acceptance is based on actual self-tests of the final commit, including relevant
  integration and clean-install/runtime checks; GitHub CI completion is not a
  delivery gate. Report failures and skips honestly. Keep CI enabled and report
  its status separately; missing private-repository CI credentials do not waive
  local runtime or reproducibility validation.
- Preserve user changes and never force-push or rewrite existing history.

# Current 0.2 source interface notes

These notes describe the current source layout. They do not announce that a
verified public package combination is available; see [compatibility](reference/compatibility.md).

- Shared optimization stages use `optimization.lifecycle`; concrete methods use
  `optimization.methods.text`, `model` and `agent`.
- Frontends load the versioned `alphahebe.api` port. Match Core CLI/GUI to this
  entrypoint; older loader paths are removed without import aliases.
- Training execution belongs to backend owners. The optional Apollo adapter
  accepts completed trajectories; it does not restore a native Apollo trainer.
- `examples/` contains 21 task/method shell launchers with embedded unified
  recipes and explicit deployment overrides. Fixed-harness solution evolution
  supports Pi-only or separately selected Apollo tools. Old bespoke
  matched/matrix/round supervisors, preset assets and
  example-specific recovery commands are not redistributed or migrated by them.
- JSON histories retain their supported read contracts. Continuing old work still
  requires its original implementation/settings/provider identities.
- The current manual is published through an explicit selection; historical
  plans and raw evidence remain in controlled development storage. Runtime skills,
  proposal API resources and attribution files retain their identities.

Validate new configurations and preserve old environments before starting a new
run. Directory changes alone do not establish scientific result equivalence.

# Version 0.1.0

See [compatibility](reference/compatibility.md) for package availability and
provider requirements.

- Frontends use the versioned `alphahebe.api` interface.
- `optimization.lifecycle` owns shared improvement stages; `methods.text`,
  `methods.model` and `methods.agent` own concrete methods.
- Backends execute training. Apollo trajectory projection accepts completed
  native records with caller-supplied scores.
- Twenty-one shell launchers embed ALE-Bench and SkyDiscover recipes. Fixed
  solution evolution supports Pi-only or explicitly selected Apollo tools.
- JSON history uses versioned contracts. Continuation requires the implementation,
  settings and providers recorded with the run.

Validate the resolved configuration before running. Runtime skills and proposal
API resources are content-bound; retain their exact identities for recovery.

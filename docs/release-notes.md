# Version 0.1.0

## Current release candidate

This branch retains current main functionality, including SelfHarness, engineering
optimization routes and the reviewed native Diana adapters. Private experiment
plans, reports, machine-specific operations, old validation material and release
construction tools are excluded from both the current tree and sanitized history.
All source commits and contribution metadata are retained; sanitized commit IDs
differ from the private development history.

This is an internal release candidate. It keeps the exact selected Diana
development dependency and active approval. It requires access to that dependency;
it is not a new publicly installable provider combination. The separately
published public artifact profile described in the installation guide remains
a distinct, fixed combination. Native model, executable, image, task and verifier
qualification remains specific to each deployment.

The source checkout keeps its tests and generic contributor guidance. Wheels and
source distributions keep runtime resources and licenses while omitting private
evidence. Historical replay requires its original environment and trust records,
which remain available in the private development repository.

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

# AlphaHebe

<img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="120">

**Use task feedback to improve agent harnesses and models.**

- **Harnesses and models.** Optimize prompts, skills, workflows, code or checkpoints.
- **Measured search.** Compare candidates within a compute budget.
- **Recoverable history.** Keep versions, scores and lineage together; resume supported runs.

[Quickstart](docs/guides/quickstart.md) · [Methods](docs/reference/methods.md) · [Documentation](docs/README.md)

## Improvement lifecycle

The model/agent **runs inference**; Hebe owns steps **1–4**.

![Model/agent Run produces trajectories and feedback. Hebe owns 1 Diagnose, 2 Propose, 3 Evaluate and 4 Select. The selected version returns to Run; history is saved throughout.](docs/assets/improvement-lifecycle.svg)

[Lifecycle details](docs/architecture/ownership.md) · [History and recovery](docs/guides/history-and-recovery.md)

## Get started

Choose [text optimization](docs/guides/text-optimization.md), [agent optimization](docs/guides/agent-driven-optimization.md) or [model learning](docs/guides/model_learning.md).

**Release status:** a verified public installation is still pending. See [installation](docs/guides/installation.md) and [compatibility](docs/reference/compatibility.md) and [validation scope](docs/reference/validation.md) for current requirements.

## Examples

Explore the [ALE-Bench and SkyDiscover recipes](docs/guides/benchmarks.md) in `examples/`.

[API](docs/reference/public-api.md) · [Integrations](docs/guides/integration.md) · [Development](docs/development/README.md) · [Release notes](docs/release-notes.md)

[Apache 2.0](LICENSE) · [Third-party notices](third_party/NOTICE.txt)

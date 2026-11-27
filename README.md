# AlphaHebe

<img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="120">

**AlphaHebe optimizes agent harnesses and models using task feedback.**

- **Harness and model optimization.** Supports prompts, skills, workflows, code and checkpoints.
- **Measured search.** Compares candidates within a compute budget.
- **Recoverable history.** Retains versions, scores and lineage; supported runs can resume.

[Quickstart](docs/guides/quickstart.md) · [Methods](docs/reference/methods.md) · [Documentation](docs/README.md)

## Improvement lifecycle

The model/agent runtime performs inference; Hebe handles steps **1–4**.

![Model/agent Run produces trajectories and feedback. Hebe owns 1 Diagnose, 2 Propose, 3 Evaluate and 4 Select. The selected version returns to Run; history is saved throughout.](docs/assets/improvement-lifecycle.svg)

[Lifecycle details](docs/architecture/ownership.md) · [History and recovery](docs/guides/history-and-recovery.md)

## Usage

Usage guides cover [text optimization](docs/guides/text-optimization.md), [agent optimization](docs/guides/agent-driven-optimization.md) and [model learning](docs/guides/model_learning.md).

**Release status:** public installation qualification is pending. Requirements and evidence are documented under [installation](docs/guides/installation.md), [compatibility](docs/reference/compatibility.md) and [validation scope](docs/reference/validation.md).

## Examples

The `examples/` directory contains [ALE-Bench and SkyDiscover recipes](docs/guides/benchmarks.md).

[API](docs/reference/public-api.md) · [Integrations](docs/guides/integration.md) · [Development](docs/development/README.md) · [Release notes](docs/release-notes.md)

[Apache 2.0](LICENSE) · [Third-party notices](third_party/NOTICE.txt)

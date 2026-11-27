# AlphaHebe

<img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="160">

AlphaHebe optimizes prompts, skills, workflows, source artifacts and model
checkpoints, with budgeted search, evaluation and recoverable run history.

## Get started

Read [installation](docs/guides/installation.md), then run a
[Quickstart](docs/guides/quickstart.md) recipe. The examples provide 21 shell
launchers for ALE-Bench and three SkyDiscover mathematics tasks.

**Public dependency qualification is pending.** These docs describe the current
0.2 source interfaces; use a verified package set. See
[compatibility](docs/reference/compatibility.md) and [validation scope](docs/reference/validation.md).

## Features

| Goal | Guide |
| --- | --- |
| Optimize prompts, skills or source | [GEPA, ComBEE, TextGrad, SkillOpt, Meta-Harness and AFlow](docs/guides/text-optimization.md) |
| Let an agent choose improvement actions | [Agent optimization](docs/guides/agent-driven-optimization.md) |
| Train and select checkpoints | [Model learning](docs/guides/model_learning.md) |
| Connect evaluators and harnesses | [Diana, Pi, OpenCode and Apollo](docs/guides/integration.md) |
| Inspect or recover a run | [History and recovery](docs/guides/history-and-recovery.md) |

Hebe owns optimization; Core supplies shared mechanisms, Diana evaluates, and
Apollo executes tasks. See [architecture](docs/architecture/ownership.md).

[Documentation](docs/README.md) · [API](docs/reference/public-api.md) ·
[Contributing](docs/development/README.md) · [Release notes](docs/release-notes.md) ·
[License](LICENSE) · [Attribution](third_party/NOTICE.txt)

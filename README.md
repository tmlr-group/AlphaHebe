# AlphaHebe

<img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="160">

AlphaHebe improves prompts, skills, workflow configurations, source artifacts and
model checkpoints. It keeps candidate identities, evaluation evidence, selection
decisions and recoverable run history together.

**Distribution status:** these are the current 0.2 source interfaces. A publicly
installable, verified Alpha dependency combination is not yet published. See
[installation](docs/guides/installation.md) and
[compatibility](docs/reference/compatibility.md) before provisioning an environment.
The existence of a public repository or a matching package version does not
establish that its artifacts satisfy a selected runtime profile.

| Goal | Start here |
| --- | --- |
| Configure a bounded experiment | [Quickstart](docs/guides/quickstart.md) |
| Optimize prompts, skills or source | [Text methods](docs/guides/text-optimization.md) |
| Let an agent choose improvement actions | [Agent optimization](docs/guides/agent-driven-optimization.md) |
| Train or select model checkpoints | [Model learning](docs/guides/model_learning.md) |
| Connect an evaluator or harness | [Integrations](docs/guides/integration.md) |
| Inspect, export or recover a run | [History and recovery](docs/guides/history-and-recovery.md) |
| Contribute | [Development](docs/development/README.md) |

Hebe owns optimization and lineage. Core supplies shared mechanisms and command
frontends; Diana owns evaluation and scoring; Apollo owns task execution and can
supply explicitly selected native trajectories. Providers are optional until a
chosen route needs them. An optimizer's proposal is not an evaluation result, and
successful execution alone does not establish an improvement.

The [RSI lifecycle](docs/architecture/ownership.md) separates feedback, proposal,
evaluation, selection and continuation. Search feedback and independent promotion
remain separate. Fixed method implementations and skill-guided agent decisions
share these contracts without substituting one for the other.

`examples/` contains 21 self-contained method shell launchers for ALE-Bench and
three SkyDiscover mathematics tasks. Recipes and defaults are embedded in the
scripts; callers select deployment, resources and explicit setting overrides. The
launchers do not include pretrained models or a ready-to-run benchmark environment.

See the [documentation index](docs/README.md), [public API](docs/reference/public-api.md),
[validation scope](docs/reference/validation.md) and [release notes](docs/release-notes.md).
License and third-party attribution are in [LICENSE](LICENSE) and
[NOTICE](third_party/NOTICE.txt).

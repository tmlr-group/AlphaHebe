# AlphaHebe

<img src="docs/assets/alphahebe-logo.png" alt="AlphaHebe logo" width="160">

AlphaHebe improves prompts, skills, workflow configurations, source artifacts and
model checkpoints. It keeps candidate identities, evaluation evidence, selection
decisions and recoverable run history together.

[Lifecycle](#improvement-lifecycle) · [Quickstart](docs/guides/quickstart.md) · [Methods](docs/reference/methods.md) · [Documentation](docs/README.md)

## Improvement lifecycle

Start with a target harness or checkpoint, the changes you allow, a task set,
an evaluator, an improvement method and a compute budget. Hebe turns task
feedback into candidate changes, measures them and records which version to
retain. The selected result can be the original version.

![AlphaHebe lifecycle: initialize, run and diagnose, propose changes, evaluate candidates, select and promote, retain and continue. Budget accounting and durable records span the loop; independent audit stays outside search.](docs/assets/improvement-lifecycle.svg)

| Stage | What Hebe does | What you get |
| --- | --- | --- |
| **1. Initialize** | Bind the target, allowed edits or training recipe, method, evaluator and limits. | A resolved run configuration and initial version. |
| **2. Run and diagnose** | Execute the baseline or selected parent through the bound runtime; interpret the task feedback available to the method. | Measurements and evidence for the next change. |
| **3. Propose changes** | Edit a prompt, skill, workflow or source artifact, or dispatch an authorized training recipe through a backend. | An immutable candidate version or checkpoint with its parent recorded. |
| **4. Evaluate candidates** | Ask the bound evaluator to measure the exact candidate; record execution status, scores, cost and configured repair checks. | Candidate evidence, with failed or uncertain executions kept distinct from valid scores. |
| **5. Select and promote** | Rank and admit candidates, choose the next parent, and freeze a result when search ends. Apply protected promotion checks when configured. | A recorded selection or a decision to retain the incumbent. |
| **6. Retain and continue** | Keep versions, lineage, measurements and decisions. Restore supported saved runs with their recorded state and budget usage. | Inspectable history, a retained result, or another bounded search round. |

Methods can combine or repeat these responsibilities. Budget accounting, edit
scope, version identity and durable records apply throughout the run. Recovery
support depends on the selected route. [Lifecycle responsibilities](docs/architecture/ownership.md) ·
[History and recovery](docs/guides/history-and-recovery.md)

Independent audit belongs to a separately authorized workflow over a frozen
version, with protected observations kept out of proposal feedback. Protected
promotion is the configured acceptance check at the end of a run. Updating the
improver's own strategy or implementation is a separate versioned change.

### Execution and evaluation

Hebe owns improvement decisions and version history. Selected adapters provide
target execution and candidate measurements; Diana owns its task execution and
scoring. Model methods use a selected training backend, with the standard SFT
and GRPO paths running through verl. Core supplies shared runtime mechanisms.
The optional Apollo adapter ingests already completed native trajectories as
training samples. [Integration boundaries](docs/guides/integration.md) ·
[Model learning](docs/guides/model_learning.md)

## Get started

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

Providers are optional until a chosen route needs them. An optimizer's proposal
is not an evaluation result, and successful execution alone does not establish
an improvement.

## Examples

`examples/` contains 21 self-contained method shell launchers for ALE-Bench and
three SkyDiscover mathematics tasks. Recipes and defaults are embedded in the
scripts; callers select deployment, resources and explicit setting overrides. The
launchers do not include pretrained models or a ready-to-run benchmark environment.

## Documentation

See the [documentation index](docs/README.md), [public API](docs/reference/public-api.md),
[validation scope](docs/reference/validation.md) and [release notes](docs/release-notes.md).
License and third-party attribution are in [LICENSE](LICENSE) and
[NOTICE](third_party/NOTICE.txt).

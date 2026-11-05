# Install a reviewed package profile

Hebe's base Python API needs Core and PyYAML. Diana, Apollo, model-training
engines and the command application are optional. Select an approved combination
from Core's compatibility register and retain its manifest, local wheels and
validation receipt. Version ranges do not replace exact artifact or runtime
provenance checks.

Use the [offline artifact consumer](docs/development/artifact-distribution.md) with its
explicit `--bundle` option to prepare a new provider directory. Choose the
smallest profile that contains the operation's providers:

| Operation | First-party wheels | Additional profile requirements |
| --- | --- | --- |
| Base artifact/history API | Core, Hebe | Base Python dependencies |
| Standalone numeric fixed/adaptive jobs | Core, Hebe | Pinned GEPA helper source, Pi SDK/Node, explicitly bounded local model endpoint |
| Fixed recipe or history command | Core, CLI, Hebe | `cli` extra; operation-specific dependencies |
| Diana evaluation/native capture | Core, Hebe, Diana; CLI for commands | `diana` extra, exact packaged pin/anchor and selected harness dependencies |
| Apollo-native model training | The explicitly approved provider combination | Apollo native API v1, separately admitted model/trainer/backend profile |

The shared exported constraints bind all Alpha names, including refusal for
unselected providers. Apply those constraints when installing extras or ordinary
profile dependencies; do not resolve private Alpha names from a public index.
A candidate source override is a development action, not an approved release.
Follow the [shared offline candidate route](https://example.invalid/private-reference)
when changing more than one first-party package.

A local Pi endpoint does not install or download a model. Its configuration must
name the endpoint, model, SDK/Node, output/request limits and local credential
variable explicitly. The [issue-69 ledger](docs/development/issue-69-baseline.md)
separates actual bounded numeric evidence from pending final-combination checks.
No CPU/MPS training engine was added by this refactor; the selected tiny CUDA
update/reload profile remains a separate Linux/NVIDIA acceptance requirement.

Existing package guides and the previous combination remain available for exact
reproduction. Use [package provenance](docs/development/package-provenance.md) for trust and
read/replay refusal, [the archived installation recipe](docs/archive/readme-before-final-layout.md#install) for the
historical approved profile, and [development instructions](DEVELOPMENT.md) for a
new isolated source checkout. Do not initialize a Diana submodule or add a
preserved old nested checkout to `PYTHONPATH`.

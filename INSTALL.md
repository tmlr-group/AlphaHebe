# Install a reviewed package profile

Hebe's base Python API needs Core and PyYAML. Diana, Apollo, model-training
engines and the command application are optional. Select an approved combination
from Core's compatibility register and retain its manifest, local wheels and
validation receipt. Version ranges do not replace exact artifact or runtime
provenance checks.

## Choose an installation

| Goal | First-party wheel selection | Package and runtime requirements |
| --- | --- | --- |
| Python artifact or history APIs | `alphacore,alphahebe` | `alphahebe` and its base dependencies. |
| Fixed recipe, unified plan and fixture Quickstart | `alphacore,alphacore-cli,alphahebe` | `alphahebe[cli]` and the current checkout for source-distributed recipes and programs. |
| Standalone numeric fixed or adaptive job | Core and Hebe. Add Core CLI for commands. | Bounded decision and optimizer endpoints. The Pi route requires Node and its pinned SDK. GEPA requires its pinned helper source. See the [improvement service](docs/guides/improvement-service.md). |
| Diana evaluation or native capture | Select the exact Core and Diana providers from `artifacts/ci-combination.json`. Add its CLI wheel for commands. | `.[diana]` plus the selected harness dependencies and workload assets. Hebe verifies Diana's installed package against its pin and trusted file anchor. [Provider provenance](docs/development/package-provenance.md) |
| Apple Silicon SFT | Core and Hebe for the trainer. Follow the example's additional provider selection for checkpoint consumption and scoring. | `apple-metal-sft`, Python 3.11+, MPS and a local verified checkpoint and batch. [MPS profile](docs/guides/model_learning.md#apple-silicon-sft) |
| Apollo-native or Linux/NVIDIA training | The approved provider combination for the selected training route. | Apollo API v1 for a native Apollo trajectory, or the declared Diana sampling profile. Install the backend, training data and accelerator dependencies from [model learning](docs/guides/model_learning.md). |

## Create a clean Quickstart environment

Set the profile in the same Bash shell you will use for the examples.
The fixture uses the CLI profile. The default includes Core and CLI, with the approved Hebe wheel as the basis for the editable installation below.

<!-- quickstart-check: hebe-profile -->
```bash
alpha_packages=alphacore,alphacore-cli,alphahebe
alpha_requirements=('alphahebe[cli]')
```

Open `docs/getting-started.md` in the reviewed AlphaCore checkout. Set the
inputs under **Install an approved wheel profile**, keep the package
selection above, and run **Install the selected profile** in the same
Bash shell from this checkout.

Check the Core receipt for the selected wheels and a validated status.

For the current unified baseline script and its matching source, replace
only the installed Hebe wheel in this dedicated environment. Verify imports
and package requirements before running.

<!-- quickstart-check: hebe-editable -->
```sh
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e .
python -m pip check
python -I -c 'import alphahebe; print(alphahebe.__file__)'
```

Expect `No broken requirements found.` and an import from this checkout.
The standalone library path can use `alpha_packages=alphacore,alphahebe`
and `alpha_requirements=(alphahebe)`. Continue to the
[Quickstart](docs/guides/quickstart.md) for commands and result checks.

## Select a trusted Diana or training provider

Use the [verified Diana evaluator runbook](docs/guides/native-diana-evaluator.md)
for a clean offline install, exact-match scoring and native sampling. See
[verified provider artifacts](docs/development/artifact-distribution.md) for bundle staging. This checkout needs Core 0.1.2 or later
within the supported 0.1 range. The older `artifacts/combination.json` binds
Core 0.1.1 for the canonical-only release. The source and Diana CI profile
uses `artifacts/ci-combination.json`. Use that file and its matching registry
document when preparing the current evaluator bundle. The approved mac-metal
subset used in the offline Quickstart covers Core and CLI with the selected
Hebe installation. Its Diana wheel is from a different profile.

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
The tiny CUDA update/reload profile has its own Linux/NVIDIA acceptance
requirements. Use the Apple Silicon SFT guide for the separate MPS profile.

Existing package guides and the previous combination remain available for exact
reproduction. Use [package provenance](docs/development/package-provenance.md) for trust and
read/replay refusal, [the archived installation recipe](docs/archive/readme-before-final-layout.md#install) for the
historical approved profile, and [development instructions](DEVELOPMENT.md) for a
new isolated source checkout. Do not initialize a Diana submodule or add a
preserved old nested checkout to `PYTHONPATH`.

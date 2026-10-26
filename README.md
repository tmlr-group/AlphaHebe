# AlphaHebe

Independent artifact optimization with bounded mutation, protected promotion
evidence, and durable version history.

AlphaHebe owns candidate search, bounded materialization, independent promotion,
and reproducible artifact history. The pinned **AlphaDiana Git submodule** runs
target harnesses and evaluates their results. AlphaApollo is not an installation
or runtime dependency for ordinary artifact optimization/evaluation. The root
`alphaapollo/` submodule is reserved for optional SFT/GRPO training. See the
[model-learning guide](docs/model_learning.md) for real numerical evidence,
durable versioning, independent evaluation and supported limitations.

**Acceptance policy: final-commit self-tests, not CI completion.** Delivery requires
actual independent installation, native Diana optimization/replay and relevant
regression checks. GitHub CI remains enabled and its status is reported separately.
Diana integration CI requires `ALPHADIANA_READ_TOKEN` (Contents: read on private
AlphaDiana); its absence does not prevent local execution with the pinned
dependency installed and does not block delivery after self-validation. See the
[validation ledger](docs/migration.md). Do not paste credentials into source or chat.

## Install

Both repositories are private; your GitHub identity needs read access to both.
Use Python 3.12 for the currently locally validated runtime environment.

```bash
git clone https://example.invalid/private-reference
cd AlphaHebe
git submodule update --init --recursive alphadiana
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --config-settings editable_mode=compat -e './alphadiana[agents]'
python -m pip install -e '.[dev,diana]'
```

For an existing checkout, use `git submodule update --init --recursive alphadiana`.
The submodule lives at the repository root, `alphadiana/`. If upgrading a checkout
that used `third_party/alphadiana`, preserve any local submodule changes first,
then run `git submodule sync --recursive`, initialize the new path, and reinstall
`./alphadiana[agents]` with the command above so an old editable installation does
not point to the old path. The explicit editable mode makes the nested Python
package importable ahead of the same-named repository-root directory.
Do not install a floating PyPI or Git version of Diana over the pinned checkout:
execution checks the imported package's exact Git revision and clean state.
See [integration boundaries](docs/integration.md) for pin upgrades and limitations.

The evaluator-owned [measurement agent](docs/measurement-agent.md) judges solver
answers without receiving reference answers. Its Pi and direct-call paths share
a strict binary protocol; execution and protocol failures remain invalid
measurements with no score. HLE calibration evidence stays private.

## Run an offline optimization

No model API key, GPU, paid endpoint or AlphaApollo checkout is required.

```bash
PYTHONPATH=. python examples/offline_source.py --output runs/offline-source
python -m alphahebe.runs runs/offline-source/history inspect offline-source
```

This is a **constructed fixture**, not a GEPA/AFlow benchmark or a certification
of another production framework. It uses AlphaDiana's real Runner, harness plugin
and exact-match scorer. A bounded source edit gets one search evaluation; a
separate held-out evaluation compares the baseline and candidate. The active
checkout is never edited. Output must be a new directory.

`summary.json` identifies the baseline, selected artifact, execution and promotion.
`selected/` contains the portable payload plus its manifest. Every tested source
version is stored in the CAS, including the search trial that was not itself the
final promotion execution.

## Improver shared contracts and agent

`alphahebe.improver` holds the provider-neutral observation, capability, plan
and job records for the improver loop, plus the contract-enforcing tool
backend, the multi-turn campaign session and the controlled execution
fixtures. Print one complete contract walkthrough (including the required
failure examples) or the five required agent decision scenarios:

```bash
PYTHONPATH=. python examples/improver_contract_walkthrough.py
PYTHONPATH=. python examples/improver_agent_fixture.py
```

The live agent runs real GPT-5.6 (default reasoning effort xhigh) through Pi
in a disposable rootless-Podman session with restricted tool permissions:
`alphahebe/integrations/codex_loopback.py` serves the OpenAI-compatible
model endpoint over the locally authenticated Codex account, and
`alphahebe/integrations/improver_pi/` drives the pinned Diana native-harness
image with an extension that registers exactly the six improver tools.
Execution is still fixture-backed until B's integration lands; live-model
results are labeled separately from fixture execution results:

```bash
PYTHONPATH=. ALPHAHEBE_PI_IMAGE=sha256:... python examples/improver_agent_live.py
```

The tool backend durably records submission intent and reserves every declared
count budget before dispatch. An interrupted or unacknowledged dispatch is
reconciled through the original job ID; it is never automatically resubmitted.
Unmeasured usage and unresolved jobs keep their reservations. Job-store adapters
must return records linked to the supplied run and request identities.

On hosts whose firewall rejects slirp4netns host-loopback traffic, pass
`--network host`: the container then shares the host network namespace, which
the run journals as an explicit isolation deviation (the extension still
blocks every non-improver tool).

## Inspect, export and replay

Replace the two IDs with values from the inspection output or `summary.json`:

```bash
python -m alphahebe.runs runs/offline-source/history export VERSION_ID runs/exported-version
python -m alphahebe.integrations.diana.replay \
  runs/offline-source/history EXECUTION_ID \
  runs/offline-source/private/promotion.json \
  --output runs/offline-source/private/replay --key replay-1 --trust-source
```

Choose a **promotion** execution for the promotion envelope above. Search trials
need their original search envelope. Replay creates a new linked record; it does
not overwrite the old result or silently substitute a changed runtime, dataset,
configuration or artifact. Source replay rebuilds a temporary workspace from the
CAS, so the original Git checkout is not needed. Exact artifact reconstruction
does not promise identical stochastic model outputs or in-flight runtime resume.

`private/` contains evaluator inputs and raw Diana results. Do not publish it or
give it to optimization methods. `--trust-source` acknowledges trusted local code:
temporary workspaces and process groups are **not an OS security sandbox**.

## Develop

```bash
python -m pytest tests -q -rs
ruff check alphahebe tests examples
ruff format --check alphahebe tests examples
python -m build
```

GEPA/ComBEE, OptimizeAnything, TextGrad and SkillOpt keep their optional upstream
dependencies; AFlow keeps its explicit upstream checkout contract. Base installs
do not import these packages eagerly. See the [capability/migration matrix](docs/migration.md)
for what is retained, what is exercised, and which integrations need explicit
model/adapter bindings. A placeholder directory does not advertise tool optimization.

The legacy Meta-Harness backend provides a scoped Pi/TypeScript adaptation: one Codex
proposer searches an allowlisted extension through Hebe/Diana. It does not
reproduce the full upstream proposer procedure, Python harness search space or
original benchmark experiments; see the method guide for the exact boundaries.

The separate **Pi optimizer Skill path** runs a real Pi agent with bounded Hebe
tools and packaged GEPA, Meta-Harness, and diagnosis instructions. It does not
invoke the legacy optimizer loops. Its Circle Packing example uses Diana,
candidate-only containers and the pinned problem's geometry predicate, retains
candidate/diagnosis provenance, and independently re-evaluates the selected
artifact. `--target pi-harness` optimizes a separate target Pi Agent's declarative
prompts, ordered stages and submission-tool description: the target generates
the program, and final evaluation calls the target again. `--target program`
retains direct solver-source optimization as a distinct mode. Arbitrary JS/TS
extensions and new tool implementations are not part of this declarative mode.
The separate `pi_source_modules.py` example demonstrates real allowlisted Python
workflow and tool implementation edits through a generic multi-file container
adapter; target-specific execution and scoring stay outside core search.
The [target workspace guide](docs/alphahebe/target-workspace.md) describes explicit
mutable/read-only scope and controlled host model services for offline Python
containers; `service_source_smoke.py` verifies real model calls without giving
candidate code credentials or network access.
GEPA's `GEPASearchConfig` profile uses pinned native parent selection, epoch
minibatches, component rotation, paired admission and ancestry-aware merges.
Pi still drives reflection and search, not a native optimizer loop. Omitting
the configuration retains the legacy full-batch/no-merge compatibility mode.
The container adapter recomputes scores from bounded numeric results outside the
candidate process and refuses unenforced resource limits. See the
[agent-driven optimization guide](docs/alphahebe/agent-driven-optimization.md)
for setup, runtime identity, limitations, and both method commands.

- [Diagnosed agent-controlled SFT/GRPO model optimization](docs/alphahebe/diagnosed-model-optimization.md)
- [Optional diagnosis-guided optimization](docs/diagnosis.md)
- [Architecture and provider integration](docs/integration.md)
- [GEPA and basic Meta-Harness: run, configure, resume](docs/method-migration.md)
- [Training-output repair checks and extra audits](docs/alphahebe/repair-acceptance.md)
- [Shared bounded candidate revision](docs/alphahebe/unified-candidate-acceptance.md)
- [Diagnosed components and execution comparisons](docs/alphahebe/diagnosed-changes.md)
- [Repeated classification and held-out validation](docs/alphahebe/repeated-classification.md)
- [Candidate versions, scoped performance and historical restore](docs/alphahebe/version-history.md)
- [HLE-Verified, ALE-Bench and EvoX Problems](docs/benchmarks.md)
- [Source provenance and validation ledger](docs/migration.md)
- [Package module map](alphahebe/README.md)
- [Agent search interruption and recovery](alphahebe/optimizer/README.md)
- [Development rules](AGENTS.md)

- [Native Pi and DeepSeek Harness optimization](docs/native-harness.md)

## Configurable task pipelines

Use `python -m alphahebe.pipeline recipe.yaml` to compose task data, mutable
artifact, execution bindings, optimizer/target/checkpoint model roles, search
scoring and independent acceptance. Numeric one-instance tasks, classification
workspaces, existing Diana envelopes and SFT/GRPO checkpoint candidates have
separate adapters under the same declared run owner. See
[the pipeline guide](alphahebe/pipeline/README.md) and
[example recipes](examples/pipelines/).

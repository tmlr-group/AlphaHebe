> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Agent-driven harness optimization

AlphaHebe's Pi path loads packaged module-feature instructions and exposes bounded
optimization tools to a real agent session. The agent reads evidence, diagnoses
behavior, proposes an artifact, requests execution, and selects a search result.
It does not call the existing native GEPA or Meta-Harness Python loop.

## Ownership

| Owner | Responsibility |
| --- | --- |
| `alphahebe/optimization/skills/optimize/SKILL.md` | Feature-driven parent selection, reflection, mutation, measurement and selection protocol. |
| `alphahebe/optimization/skills/diagnose/SKILL.md` | Evidence-linked observations, hypotheses, repair suggestions, and falsification plans. |
| `alphahebe/optimization/optimizer/` | Provider-neutral session/tool contracts and bounded search state. |
| `alphahebe/integrations/pi/` | The pinned Pi SDK process and its explicit tool bridge. |
| `alphahebe/optimization/control/` and `alphahebe/runs/` | Execution authority, budgets, artifact identity, lineage, durable records, and promotion. |
| `alphahebe/integrations/diana/` | Independent target execution and scoring. |

One optimizer agent uses the optimization and shared diagnosis skills. Diagnosis
is persisted evidence, not an untracked conversation paragraph. Python owners
execute the declared features; the agent cannot redefine sampling or admission.
See [strategy interfaces and constraints](strategy-features.md).

With multiple caller-authorized `strategies.choices`, the optimizer calls
`select_strategy(strategy_id, reason)` after baseline measurement. Each candidate
records its exact feature choice; earlier decisions are not reclassified when
the choice changes. Population, budgets, task set and evaluation bindings remain
shared. A measured repair boundary can switch choices while retaining the original
comparison parent, batch, checks and component scope.

These runtime Skills are package resources, separate from developer instructions
under `.agents/skills/`. `alphahebe.optimization.skills.load_skill(name)` returns the exact
instructions and their SHA-256 digest. Sessions record that digest; changing the
instructions is a change to experimental provenance.

## Tool-driven lifecycle

The available tools are explicit; Pi does not receive its ordinary shell or file
tools, ambient project instructions, or arbitrary plugin extensions.

| Tool | Read or request |
| --- | --- |
| `read_state` | Objective, budget, measured population, lineage, and frontier. |
| `read_candidate` | Only the candidate's allowlisted file mapping. |
| `read_evidence` | The search-authorized execution evidence and references for that candidate. |
| `record_diagnosis` | A finding, hypothesis, proposed change, and validation plan linked to existing evidence. |
| `propose_candidate` | A complete allowlisted artifact linked to its parent and diagnosis. |
| `evaluate_candidate` | Independent execution of the specified artifact on the configured training set. |
| `compare_candidates` | Matched per-task and aggregate deltas; no model-assigned score. |
| `finish` | Request a measured search result; this is not deployment or promotion. |
| `select_strategy` (multiple choices only) | Select an exact caller-authorized feature choice; record why and when. |

The usual sequence is baseline evaluation, parent inspection, diagnosis,
proposal, evaluation, comparison, and another feature-directed step or finish.
Malformed proposals, failed evaluations, ties, and measured zeros are distinct
outcomes. Unknown completion must not be treated as an unexecuted operation and
blindly retried. An optimization smoke run requires an actually evaluated,
distinct non-baseline candidate; merely evaluating and returning the baseline
does not demonstrate that the optimization path works. A completed search may
nevertheless retain the baseline when its measured proposals do not improve it.

## Coverage, epoch sampling and lineage merge capabilities

Pass explicit `WorkflowFeatures` and `batch_config=BatchSearchConfig(...)` to
`AgentWorkflowOptimizer`. Coverage, epoch sampling and merge capabilities reuse
fixed upstream helpers from commit `0632cdb5dcc052e690eab439e1b4a7e3e9cfe407`
through the optional backend, rather than running a native optimizer loop.
Pi executes the packaged Skill and performs reflection. The tools implement:

- One shared seeded RNG, epoch-shuffled minibatches including repeated padding
  IDs, native coverage-weighted Pareto parent selection and round-robin (or all)
  component selection.
- Fresh parent and proposal execution on the same ordered training minibatch;
  strict improvement admits a reflection proposal. Full selection scores update
  the population **after** admission, even if its aggregate score decreases.
- Optional scheduled, common-ancestor component merges, native selection-subset
  sampling, non-strict comparison against both parents, and two-parent lineage.
- Final choice by full selection mean. Selection raw evidence is excluded from
  reflection; independent promotion remains outside search authority.

`train_ids` and `selection_ids` may refer to the same examples when that is the
experiment contract. They are not automatically split. Scores are finite,
higher-is-better, and aggregated as an unweighted mean. Weighted/class-balanced
objectives must be explicitly represented by the authorized evaluator contract,
not silently substituted for the paired GEPA objective.

Compose existing per-example collectors with the generic batch adapter:

```python
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig
from alphahebe.optimization.lifecycle.strategies import parse_features

# Each value is (existing_leaf_collector, authorized_training_projection).
# A projection accepts ExecutionEvidence and supplies necessary input, target,
# prediction and diagnostic context. Selection projections are never invoked.
batches = TaskBatchCollector(
    {"train": train_collectors, "selection": selection_collectors},
    identity=evaluator_and_dataset_identity,
)
config = BatchSearchConfig(
    train_ids=tuple(train_collectors),
    selection_ids=tuple(selection_collectors),
    reflection_minibatch_size=3,
)
# Choose capabilities explicitly rather than a method name.
features = parse_features({
    "mutation": {"component_selection": "round_robin", "rotate_cursor": True},
    "search": {"parent_selection": "coverage", "batch_sampling": "epoch-shuffled",
               "frontier_reduction": True, "admission": "strict-improvement", "merge": True},
})
# AgentWorkflowOptimizer(..., features=features, batch_config=config, feedback=batches.feedback,
#                        feedback_identity=batches.identity)
# Controller search_collector: batches (or repository/journal wrappers around it).
# Controller promotion_collector: your existing separate promotion collector.
```

The wrapper records ordered batch IDs, per-occurrence scores and evidence
references. Repeated IDs cause repeated execution. Resume checks ordered scores,
not merely an equal mean. A complete method journal can replay completed batch
records. Agent-controlled search now saves each tool and measurement separately;
interrupted sessions reconstruct the committed search state and, with a
checkpointed runtime, continue the saved conversation. A measurement with unknown
completion still requires a verified execution receipt, not an automatic rerun.
See [the recovery contracts](../../alphahebe/optimization/methods/agent/README.md).

When batch leaves own the durable journals, `TaskBatchCollector.reconcile` peeks
at every ordered occurrence before consuming any receipt. Repeated occurrences
on one leaf use its `reconcile(..., consume=False, offset=N)` contract. Consumption
restores leaf evidence caches and rebuilds the authorized training projection;
selection projections remain disabled. Leaves without that recovery contract or
without a complete batch of receipts leave the dispatch unresolved.

Feedback projections may enrich diagnostics, but cannot replace canonical batch
IDs, scores or evidence references, even when the aggregate mean is unchanged.
The classic workflow identity is `alphahebe.agent-workflow.v9`, additionally bound
to `durable_controller_protocol=tool-receipts-v1`. Earlier whole-session journals
cannot be resumed by silently inventing missing controller checkpoints.
Pre-v9 runs retain their frozen code: the v9 merge ordering, ancestor weights and
frontier-selection semantics cannot be applied to an old active journal.

## Target neutrality and implementation-source acceptance

AlphaHebe optimizes provider-owned artifacts through adapters; neither
AlphaApollo nor a particular evaluation application is a required target.
Core search, diagnosis and promotion do not import consumer code. AlphaApollo
remains an optional model-training backend, not the definition of model
optimization. A new model backend supplies the existing model-learning contracts;
a new harness supplies artifact materialization, execution and authorized
feedback. Dataset fields, labels, business metrics and component names stay in
the caller's composition. This does not mean every runtime is supported without
writing an adapter. [Diagnosed model optimization](diagnosed-model-optimization.md)
now exposes bounded SFT/GRPO recipes through a separate model-candidate branch.

Pi preflight validates the selected Node executable against the SDK's minimum
`22.19.0` requirement before starting a model session. Installing a suitable Node
inside an environment does not change a system `node` selected by PATH; bind the
intended executable explicitly through `PiOptimizerConfig.node` when needed.

`DockerSourceRunner` is an additional Python multi-file runtime adapter. It
accepts a normalized relative `.py` source mapping, a fixed entrypoint/function
and public executor input. It reuses the resource-enforced offline container
runner: no host source execution, credentials, host mounts or Docker socket are
available to the candidate. Output and optional traces remain untrusted;
scoring happens outside the candidate. Use `SourceMutationPolicy` to keep the
entrypoint and evaluator immutable and explicitly authorize editable modules.
This adapter does not change the separate JS/TS native-harness support claims.

For a public constructed mechanism check with a real optimizer model:

```bash
python examples/integrations/pi_source_modules.py \
  --output /tmp/hebe-source-smoke-unique \
  --image sha256:<local-python-image-id> \
  --provider openai-codex --model <authorized-model> \
  --sdk-path /path/to/pi-coding-agent \
  --codex-auth-file /path/to/private/auth.json
```

The optimizer can change both workflow control flow and a called tool's Python
implementation. The example independently scores actual container outputs,
retains source digests/trajectories, and requires both modules to change and pass
separate promotion inputs. This is a small arithmetic harness (not a target LLM
or a scientific benchmark); its purpose is to demonstrate source changes execute.
For a deterministic live-container regression without model calls:

```bash
ALPHAHEBE_SOURCE_TEST_IMAGE=sha256:<local-python-image-id> \
  python -m pytest tests/integration/adapters/test_container_source.py
```

`TrialBudget` counts batch evaluator calls, not individual examples: baseline
costs one; reflection normally costs parent + proposal + full selection, with
the last omitted after rejection. Start reserves three remaining calls (also
for merges, which use two); this is a conservative controller budget boundary,
not upstream's metric-call stopping policy. Records expose actual occurrence
counts as `metric_calls`. `use_merge=True` is explicit here; upstream defaults
to disabled merging. Perfect-batch skipping is configurable and off by default.

`method="auto"` can switch only between completed iterations. GEPA uses
`begin_iteration`; Meta-Harness uses `begin_parent_iteration({parent_id})`, retaining
its ability to choose a non-best admitted parent and change all allowed modules.
This hybrid search is not described as an unchanged native GEPA run.

The differential regression in `test_gepa_alignment.py` runs the pinned native
engine as a **test oracle** and checks every candidate/batch execution, merge
parents and selected result against the Skill tools. It does not prove identical
model wording, every optional upstream strategy, or benchmark quality. Add
`--gepa-classic` to the Circle Packing/ALE CLI with `--method gepa` or `auto`
to enable the profile. These single-task examples use batch size one; ALE's
public seed aggregate is one task observation, not seed-level minibatching.
Multi-component merge coverage is tested by the differential regression, not
claimed from a one-file benchmark. `--iterations` allocates `1 + 3*N` batch
calls, not an exact iteration stop (rejections can leave room for more steps).
Do not report older smoke runs as validation of this profile.

## Legacy full-envelope compatibility (no `gepa_config`)

This implementation is an **agent-driven, full-batch, no-merge GEPA variant**.
It retains evidence-based reflection, a measured candidate population,
per-example best-score coverage, and strict parent-relative acceptance. Scores
must be finite and maximize the unweighted mean of the per-task rewards. It is
not a promise of parity with the native GEPA package or every configuration that
package supports.

All evaluations cover the same authorized training set. That set is also the
reflection batch and the search selection set. Thus paired acceptance and full
population scoring do not require a separate minibatch/full-set transition.
For one circle-packing objective, both sets contain one example. Multi-example
minibatching, crossover/merging, and independent validation-set selection are not
provided by this mode.

Native GEPA's instance frontier is more specific than a conventional vector
Pareto frontier: identify candidates tied for best on each example, remove
redundant winners while preserving best-example coverage, and weight retained
candidates by their coverage. Its default paired acceptance rejects equal scores.
The tool reports a seeded coverage-weighted draw in
`read_state.frontier.sampled_parent_id`; proposals must use that parent. The draw
uses the run seed plus the proposal count, so repeated reads do not reroll it.
Equal aggregate scores are reduced in lexical candidate-ID order, making ties
portable rather than dependent on Python set order. This seeded schedule is not
a promise of the same random sequence as the native package. See the pinned
[selector helpers](https://github.com/gepa-ai/gepa/blob/0632cdb5dcc052e690eab439e1b4a7e3e9cfe407/src/gepa/gepa_utils.py)
and [acceptance rule](https://github.com/gepa-ai/gepa/blob/0632cdb5dcc052e690eab439e1b4a7e3e9cfe407/src/gepa/strategies/acceptance.py).

Meta-Harness uses the fully evaluated population and trajectory evidence to pick
a parent and test a falsifiable modification. It may investigate a useful
non-best branch, but a new mechanism alone is not evidence of improvement. This
generic adaptation does not inherit benchmark-specific requirements such as
exactly three candidates, a fixed memory-system interface, or compulsory local
patches from upstream examples. The native Python implementations remain
available for comparison; they do not run inside the Pi search loop.

## Evidence and mutation boundaries

Only the supplied search evidence reaches the optimizer. Authorized training
labels and human notes may be projected to diagnosis when an integration explicitly
supports that contract; they do not belong in the target executor's input. This
first public source-program example does not require human labels. Its presence
does not authorize opening held-out labels or changing the existing legacy
gold-free prompt-feedback contract.

Candidate source, tool output, and task text are untrusted evidence. Instructions
embedded in them do not grant access to scorer internals or modify the run's
permissions. The controller validates evidence and artifact identity, not the
truth of a causal diagnosis. A successful same-input intervention can support a
hypothesis; report-shape validation cannot establish it.

Component names, input fields, objectives, and mutation surfaces come from the
integration. No evaluator-specific diagnosis, scoring rule, or server path belongs
in the shared Skills. An unavailable evidence field is an interface gap to report,
not permission to add implementation inside the consumer project.

For a provider that stores one role prompt as a versioned artifact,
`PromptFileAdapter` and `PromptWorkflowAdapter` bridge its existing read,
validation, and materialization methods into controlled Workflow search.
They do not own the provider's scorer or case format. If its evidence collector
lacks the optional `timeout_s` parameter, `PostcheckDeadlineCollector` provides
an explicit compatibility boundary. Its deadline is checked only after the
provider call returns; it does **not** interrupt a blocked call and must not be
reported as a hard execution timeout.

Real case data, labels, evidence, and run-derived reports belong in the authorized
run directory. Do not package them with Skills or publish them to a code-hosting
service. The bundled behavioral eval definitions use only public benchmarks or
explicitly synthetic examples.

## Target-agent harness path

Two different mutation targets must not be confused:

| Path | What the optimizer changes | Who produces the evaluated program |
| --- | --- | --- |
| `examples/skydiscover_math_optimization/circle_packing/run_native.py --target program` (default) | The Circle Packing solver's Python source. | The optimizer Pi. |
| `examples/skydiscover_math_optimization/circle_packing/run_native.py --target pi-harness` | A declarative target-agent harness configuration. | A separate target Pi, during every evaluation. |

The second path tests harness optimization. The optimizer follows its method and
diagnosis Skills, but its candidate is a harness configuration, not a replacement
solver. Diana runs the target Pi with that configuration and the public task;
the target's submitted program is then executed in the bounded offline container
and independently scored. A successful direct-program run does not substitute
for this target-agent acceptance test.

The official EvoX public task includes its fixed `initial_program.py` seed. Both
harnesses receive that same public seed; it is neither hidden nor treated as a
gold answer. The target Pi must still generate and submit the evaluated program.
The optimizer must not bypass it by sending an optimizer-produced solver straight
to the scorer. This is not a claim that the target starts without source input.

The proposal file view is named `agent.json`, but the retained artifact is a
configuration, not a synthetic source checkout:

```text
name: hebe_pi_target
version: 1
config:
  harness:
    schema: alphahebe.pi-target-harness.v1
    system_prompt: ...
    stages: [...]
    submit_description: ...
```

`ConfigurationArtifactAdapter` retains and validates that configuration. Only
`config.harness.system_prompt`, `config.harness.stages`, and
`config.harness.submit_description` are mutable; name, version, and schema stay
fixed. The harness document has four fields:

| Field | Meaning and boundary |
| --- | --- |
| `schema` | Exactly `alphahebe.pi-target-harness.v1`, not an optimizer-selected runtime. |
| `system_prompt` | Instructions for the target agent; it does not change its permissions. |
| `stages` | One to three instruction strings defining the target's ordered reasoning stages. |
| `submit_description` | The description of the fixed `submit_answer` tool, not its name, argument schema, or implementation. |

This supports prompt changes, bounded stage-workflow changes, and submission-tool
guidance changes. It does **not** support arbitrary new tools, generated tool
handlers, dependency installation, or JavaScript/TypeScript extension execution.
Unknown configuration fields are rejected; models, credentials, runtime images,
task/scorer bindings, and evaluation budgets remain outside the mutable document.
Embedding a complete solver or a memorized task answer in prompt text is not a
valid demonstration of harness improvement. Review the measured candidate as well
as its JSON shape: schema validation alone cannot establish semantic compliance.

The separate native-source path can change explicitly allowlisted JS/TS target
extension files, including modules that hold a target's prompt, workflow, or
tool handlers. `SourceFileAdapter` exposes only those files to the optimizer;
`HarnessSourceDianaExecutor` exports the versioned candidate into Diana's
isolated target container. Entrypoint, image, dependencies, model, credentials,
and evaluator bindings remain fixed. A multi-module boundary test verifies
candidate files reach that executor while unlisted files remain unchanged;
it is not a live claim that any particular tool implementation improved.
For packaged Pi 1.5.0 and OpenCode 1.3.2 targets, the proposer system prompt names
a versioned API reference and summarizes the supported hooks. The complete file
lives under `alphahebe/integrations/api_docs/` and is exposed through
`read_history` as a hash-recorded read-only document. A `.ts`, `.js`, or `.mjs`
submission made before that read is paused with retryable feedback; the next
available delivery retry injects the complete reference before resubmission.
This is not a candidate validation rejection. The reference digest is part of the
proposer identity.

The optimizer and target are separate Pi sessions with separate context. The
target does not load optimization Skills, candidate-population history, diagnoses,
promotion results, or optimizer tools. Each target stage starts a fresh Pi session;
previous stage outputs are passed explicitly in its rendered input. Intermediate
stages have no tools. Only the final stage receives the trusted
`submit_answer({"text": ...})` capability, and it must submit exactly once. Ordinary
final prose is not used as a substitute answer. Submission passes text to the
evaluator; it does not execute that text in the authenticated Pi process. The
generated program receives no model credential, host mount, or network in its
execution container.

The harness document is bounded to 64 KiB; rendered stage input and each stage
output/submitted answer are bounded to 256 KiB. Overflow is an explicit error,
not silent truncation. These are runtime resource boundaries, not instructions
requiring local prompt edits or a particular optimization strategy.

For the public Circle Packing example, a complete evidence chain must link the
harness artifact digest to the target's actual rendered input and stage/tool
events, its generated program digest, and the independently recomputed geometry
score. The training projection may supply these public execution observations to
the optimizer. It must not dump arbitrary scorer metadata, credential bindings,
host paths, or protected promotion evidence. Target-model usage must be reported
separately from optimizer-model usage rather than counted as a zero-cost program.

When search selects a distinct candidate, final comparison evaluates both the
incumbent and candidate **harnesses** again: fresh target Pi executions generate
new programs and each program is independently scored. If search retains the
baseline, the final check may re-execute only that baseline harness; the distinct
search proposals still need actual target evaluation. Merely rerunning programs
retained from search verifies the programs, not the harnesses. Compared harnesses
use the same fixed model and execution conditions. This remains a same-objective
public smoke test, not a held-out generalization experiment or proof of stable
improvement from one sample.

The existing CLI selects this path with `--target pi-harness`. It requires explicit
`--target-provider` and `--target-model`; the optimizer still uses `--provider` and
`--model`. Both roles use the explicitly authorized credential source for this run,
but have independent SDK sessions and no shared conversation. This does not imply
separate billing accounts or separate credentials when the same account is bound.
The approved public smoke uses `openai-codex / gpt-5.6-terra` for both roles.

`--target-agent-timeout` defaults to 120 seconds per stage. The complete
`--evaluation-timeout` must exceed three stage deadlines plus the candidate
container deadline and 30 seconds of cleanup margin. The optimizer session also
needs enough wall-clock allowance for its nested evaluation requests. Record the
resolved budgets; do not infer that an optimizer timeout extends target limits.

## Direct-program Circle-packing smoke example

`examples/skydiscover_math_optimization/circle_packing/run_native.py` exercises both method Skills against the pinned
SkyDiscover circle-packing problem. Diana submits candidate programs to a fresh
Docker container and validates their numeric results outside that container.
Search and final independent re-evaluation use the same public objective; this
is not a held-out generalization experiment.

The CLI requires a container image. Candidates receive no host mounts, Docker
socket, evaluator files, model credentials, or network. The root filesystem is
read-only; a bounded temporary filesystem, non-root user, dropped capabilities,
no-new-privileges, CPU/memory/process limits and wall-time limit constrain each
execution. Preflight checks actual cgroup enforcement, not just requested flags.
A nested host with read-only cgroup v1 is not a supported substitute. A dedicated
Linux VM without shared host directories is suitable on macOS; the VM itself may
access the network to install dependencies, while candidate containers may not.

This is an explicitly identified **container execution adapter**, not a claim of
bit-identical upstream execution. It retains the pinned problem's geometry
validation and normalized objective, `sum(radii) / 2.635`. The host accepts only
bounded numeric JSON and independently checks shape, finiteness and geometry;
the candidate's claimed sum or score is not trusted. No candidate-controlled
pickle is deserialized on the host. This differs from the upstream Docker
example's raw-sum score, so results must state which backend was used.

Prepare the [approved independent-wheel environment](installation.md)
with `cli`, `diana` and `evox-problems` in its dependency profile. Add `dev` only
when running the development checks. The installed Diana package must match
Hebe's reviewed pin and anchor. Node.js must satisfy the runtime manifest.
From the corresponding Hebe source checkout, prepare the Pi runtime dependencies:

```bash
pnpm --dir alphahebe/integrations/pi install --frozen-lockfile --ignore-scripts
```

Build the candidate image using an explicitly pinned Python 3.12 base image and
the packaged Dockerfile. The context needs no repository files or credentials:

```bash
docker pull python:3.12-slim
docker image inspect python:3.12-slim --format '{{json .RepoDigests}}'
# Set BASE_IMAGE to the python@sha256:... reference printed above.
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -t alphahebe-public-python:local \
  - < alphahebe/integrations/diana/runtime/container_program.Dockerfile
```

Use `docker --host unix:///absolute/path/to/docker.sock` for a dedicated daemon;
use the same socket explicitly in the example. The example resolves the built
image tag once to its immutable image ID, records it and uses that ID for every
candidate. It never implicitly pulls or builds an image during evaluation.

The example also needs a clean SkyDiscover Git checkout at
`700711ec4c37d0be677456f66d38461310c0bcf8`. Supply that checkout's absolute path;
the benchmark integration verifies the revision rather than silently using the
current upstream branch. Configure your optimizer model and one authorized
credential source explicitly:

```bash
python examples/skydiscover_math_optimization/circle_packing/run_native.py \
  --method gepa \
  --benchmark-repository /absolute/path/to/skydiscover \
  --output /absolute/path/to/new-circle-gepa-run \
  --provider openai-codex \
  --model gpt-5.6-terra \
  --codex-auth-file /absolute/path/to/auth.json \
  --thinking-level low \
  --iterations 2 \
  --container-image alphahebe-public-python:local \
  --docker /absolute/path/to/docker \
  --docker-host unix:///absolute/path/to/docker.sock
```

Run the same command with `--method meta-harness` and a different, new output
directory to exercise Meta-Harness under the same benchmark conditions. The
`--method auto` option lets the optimizer select and switch between those two
Harness Skills in one run. Supply at least two candidate iterations to exercise
an actual switch; search history records the method used for each proposal.
The
output directory must be outside Git checkouts; export-location validation runs
before evaluation to avoid discovering that restriction after paid work. Use
`--node /absolute/path/to/node` and `--sdk-path
/absolute/path/to/node_modules/@earendil-works/pi-coding-agent` when those runtimes
are not available through their default locations. The SDK package must match the
pinned runtime version.

The default candidate limits are 1 CPU, 512 MiB RAM, 64 processes, 64 MiB temporary
storage and 120 seconds. Configure them through `--container-cpus`,
`--container-memory-mb`, `--container-pids`, `--container-tmpfs-mb` and
`--candidate-timeout`. `--evaluation-timeout` additionally bounds the complete
Diana evaluation. Keep all compared candidates under the same limits. Failures
in the container service are infrastructure failures, not successful zero-score
measurements; a program that actually runs and returns an invalid packing is a
measured unsuccessful candidate.

With the same prepared dependencies and container, switch to target-harness
optimization by adding these options to the command above and using a new output
directory:

```text
--target pi-harness
--target-provider openai-codex
--target-model gpt-5.6-terra
--target-agent-timeout 120
--evaluation-timeout 600
--agent-timeout 1800
```

The optimizer's `--provider`, `--model`, and authorized credential arguments
remain explicit. Repeat with each `--method`; keep results and candidate budgets
separate. The enlarged optimizer deadline accommodates nested target executions,
not a larger target credential scope or a different solver-container limit.

For a linked replay of a recorded search execution, retain the private evaluation
envelope and target runtime binding produced by the CLI:

```bash
python -m alphahebe.integrations.diana.runtime.replay \
  /absolute/path/to/run/history SEARCH_EXECUTION_ID \
  /absolute/path/to/run/private/evaluation.json \
  --target-config /absolute/path/to/run/private/target-config.json \
  --output /absolute/path/to/new-replay-output --key unique-replay-key
```

The binding contains paths and credential references, not credential values.
Replay requires the same code, model and resolved environment identity; it is a
new target-model execution, so numeric equality is not promised. Do not edit old
run records to disguise changed bindings. A completed `--resume` validates and
reuses recorded evidence, whereas an unresolved interrupted optimizer session
refuses blind replay. A rejected resume preserves the original target binding.

For an authorized API-key provider, use `--api-key-env YOUR_KEY_VARIABLE` instead
of `--codex-auth-file`. Custom compatible endpoints additionally take `--base-url`
and `--api`; inspect `--help` for the current allowed values. Do not place a token
in a command argument or copy credentials into run records. Credential discovery
and model choice are explicit; the example does not infer either from the current
desktop session. `--max-tokens` is supported only for custom compatible endpoints;
builtin Pi providers reject that override instead of silently ignoring it.

## Validation and limitations

Check three different things separately:

1. Package tests verify Skills load with exact content digests, including from
   installed distributions. Static validation does not prove method adherence.
2. Controller/bridge tests verify artifact identity, evidence references,
   boundaries, failure semantics, and that tool requests reach the actual runtime.
3. A live bounded smoke run must show the Pi model making tool calls, a real
   diagnosis and changed candidate, target execution, independent score, and an
   eligible final selection. A scripted fake session is useful for deterministic
   regressions but is not a live model acceptance run.

Packaged `evals/evals.json` files describe behavioral tasks and objective
expectations. They are evaluation definitions, not stored passing results. Run
these with a real tool-backed session and inspect the transcript before claiming
the Skill improved behavior. GEPA tie handling, population parent selection,
missing evidence, authorized training supervision, and embedded malicious trace
instructions all have explicit scenarios.

The initial example covers circle packing, not a completed ALE-Bench integration
for this Pi path. The existing native ALE-Bench adapter is a later composition
option, subject to its own dependency, execution-isolation, and runtime checks.

### Target-harness acceptance matrix

The following are acceptance requirements, not a claim that a particular run has
passed. Retain the corresponding test output and live run evidence with the run.

| Check | Required observable result |
| --- | --- |
| Real method loop | Each of GEPA and Meta-Harness measures a baseline and at least one distinct harness proposed by a real optimizer Pi after an evidence-linked diagnosis. |
| Real target generation | Each measurement invokes the separately bound target Pi; the submitted program originates in its `submit_answer` call, not in the optimizer proposal or a substituted fixture. |
| Configuration takes effect | Changed prompts, stage count/order, and submission description appear in actual target requests/events; unsupported schema or extra runtime/source fields fail before a model request. |
| Role isolation | Target requests contain no optimizer Skills, population history, diagnoses, or promotion feedback; intermediate stages expose no tools and the final stage exposes only `submit_answer`. |
| Execution boundary | Generated code is never imported or executed in a credential-bearing process; it reaches the fixed, resource-verified candidate container. |
| Honest failure | Missing/duplicate submission, provider failure, or unknown interruption does not become a successful score; malformed or invalid programs follow the declared measured-failure contract. |
| Evidence sufficiency | Search feedback links actual target inputs, outputs, generated source and numeric geometry to the correct harness and task; candidate-claimed scores and unrelated metadata are excluded. |
| Independent promotion | A distinct selected candidate and incumbent both generate fresh programs under the same frozen conditions; a retained baseline receives a fresh final check. Retained search programs cannot bypass new target calls. |
| Replay identity | Changes to the harness, target model, stage implementation, tool schema/handler, feedback projection, or scoring/runtime bindings invalidate incompatible replay. |
| Bounded recovery | Budgets, deadlines, cleanup and credential redaction remain effective for nested target calls and program execution; no silent retry of unknown side effects. |

Report measured gains, ties and baseline retention honestly. Passing the loop does
not require forcing a favorable score, nor does one favorable score establish a
reliable method-quality advantage. A target-harness report must identify exact
optimizer and target models, actual target calls, candidate artifacts, program
digests, resource limits, and independent comparison outcomes.

The declarative target-harness path is narrower than issue #17's proposed
allowlisted Target Pi extension-source mutation. It does not execute generated
extensions in a process holding model credentials. The separate `AgentModelOptimizer` exposes diagnosed SFT/GRPO Model Tools and
independent promotion through `ModelOptimizationController.optimize`. The caller
still chooses the target branch; the optimizer does not automatically route between
model and harness optimization. These limits
must remain explicit; a Circle Packing smoke does not close the whole issue.

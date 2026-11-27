> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../../../docs/guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Configurable pipelines

Run a complete recipe with `python -m alphahebe.workflows.fixed recipe.yaml`.
`--validate` compiles the recipe without importing task bindings, loading data,
reading credentials, or running a model. Adapter capability checks happen when
the task is composed, before the optimizer starts. Validation alone is not an
execution or an experiment result.

`config.py`, `runtime.py` and `task.py` own recipe parsing, dispatch and shared
task contracts. Task-specific composition belongs to `tasks/`; the dispatcher
loads only the selected composer.

The recipe separates seven decisions: run ownership, model roles, task and
metric, mutable candidate, execution, search, and final acceptance. Public
fields are strict; adapter options are validated by the selected adapter.
Relative declared paths and Python binding paths belong to the YAML directory.
Factory arguments remain literal values; `inject` explicitly supplies context
objects. Factories are trusted application code, never proposed candidate code.

The [optimization modules](../../../docs/architecture/optimization-modules.md) separate
diagnosis, mutation and acceptance under a search scheduler. YAML composition,
task adapters, execution, receipts and recovery retain their shared infrastructure
owners. Both numeric/source objectives and classification objectives use these
same responsibilities; task differences come from the declared bindings/scoring.

## Models

`models.optimizer` is the Pi model that diagnoses, proposes and controls search.
It consumes the complete `PiOptimizerConfig`, including provider, model,
thinking, endpoint, credentials by reference, deadlines, and compaction.

`models.target` describes the model actually called by the target Agent.
It has `provider`, `model`, `backend`, optional `base_url`/`api_key_env`, and
backend settings in `options`. Executor factories can receive it through
`inject: {model: model}`. The executor must expose an effective model identity,
or a trusted `model_identity` binding must return that identity. Every declared
setting is compared before execution. A frozen consumer cannot switch models
just because a new name appears in YAML: a mismatch fails before model calls.
Source-only numeric benchmarks do not need a target inference model.

`models.initial_checkpoint` belongs to model candidates. Supply a checksummed
manifest or a capture descriptor with `directory`, `format`, `tokenizer_files`
and `template_files`. The actual checkpoint policy is bound to sampling and
every SFT/GRPO training request; a display model name is not a checkpoint.
Deterministic classification grading has no judge-model setting.

## Task adapters

- `workflow`: numeric observations with caller-owned dataset, candidate and
  executor factories. The executor returns a finite `score` and JSON `evidence`
  for each occurrence/repeat. It receives only public inputs. This supports a
  single repeated objective, unbounded scores, and minimizing metrics. See
  `tests/fixtures/legacy_examples/workflows/fixed/numeric.yaml` and its deterministic demonstration binding.
- `classification`: labeled datasets or JSONL field mappings, source workspace
  setup, executor factory and runtime/model identity bindings. Public inputs
  reach the target; labels and authorized training guidance reach reflection
  after execution. Existing setup return tuples can be mapped with explicit
  `returns` indices. See `tests/fixtures/legacy_examples/workflows/fixed/classification.yaml`.
- `diana`: configured per-task immutable evaluation envelopes and executor
  bindings over the existing Diana collectors, artifact materialization and
  protected promotion controls. Benchmark-specific scoring stays in its
  existing integration. See `tests/fixtures/legacy_examples/workflows/fixed/diana.yaml`.
- `pi-native-program`: a Pi harness generates Python programs, executed in native
  macOS Seatbelt or Linux bubblewrap/seccomp isolation and scored by the original
  verifier. Currently binds prepared
  EvoX catalog entries, with independent optimizer/target models. Reuses Diana
  search, protected promotion, selected export and post-selection audit. See
  `tests/fixtures/legacy_examples/workflows/fixed/pi-native-program.yaml` (both roles use medium thinking) and
  [native settings](../../../docs/guides/pi-native-program-recipes.md).
  For editable Pi application modules instead of the three declarative fields,
  use `candidate.kind: source` with `tests/fixtures/legacy_examples/workflows/fixed/pi-source-program.yaml`;
  [source settings](../../../docs/guides/pi-source-program-recipes.md) describe the separate
  credential-free Node sandbox and trusted model broker.
- `model`: SFT/GRPO recipes, bound trainer, training evaluator and independent
  promotion evaluator. See `tests/fixtures/legacy_examples/workflows/fixed/model.yaml`; real checkpoint
  and backend bindings must be supplied by the caller.
- `factory`: an explicitly imported application factory returning the canonical
  `WorkflowTask` or `ModelTask`. It receives only explicitly injected context.

Candidate kinds are `prompt`, `configuration`, `source`, and `model`. A
workflow candidate factory returns its incumbent, its declared `candidate_kind`,
and the existing file proposal adapter. It can also supply read-only context and a component map. This keeps
task-specific prompts, filenames and business scoring outside generic search.

## Search and scoring

Workflow recipes declare `strategies` with diagnosis, mutation, acceptance and
search features. Parent selection, batch sampling, component scope and paired
admission are independently configurable. `strategies.choices` binds exact
caller-authorized search/mutation combinations; the optimizer can select only
those IDs. Model checkpoint recipes use `search.kind: model` and retain their
fixed recipe contract. See [feature interfaces and constraints](../../../docs/guides/strategy-features.md).

`search.iterations`, `max_trials`, `max_tool_calls`, revision allowance, reflection
size and seed remain controller limits. Acceptance owns extra-task count;
diagnosis owns paging; mutation owns component selection. Coverage, epoch sampling
and lineage merge features use the existing pinned optional helper backend.
Agent-parent seeded search requires no optional backend. Legacy `search.method`
and old batch flags are expanded once; mixing them with `strategies` is refused.

`search.scoring.quality_direction` is `maximize` or `minimize`. Raw measurements
remain raw in evidence. Quality-only search requires neither `[0,1]` scores nor
classification agreement. Normalize only by declaring `quality_bounds`.
Repair and extra-task scoring are opt-in, with explicit weights and evidence
requirements. Numeric extra modes are `quality` and `quality-improvement`;
`accuracy` and `net-improvement` require binary classification observations.
Composite scoring requires declared bounds. Classification population weights
can make minibatch scores exceed 1, so bounds must cover the actual batch metric.

`revision.strategy: sequential-repair` runs every configured revision, even when
no repair checks are enabled. It ranks every measured version against the
original parent and frozen parent audit. `repair-until-pass` stops according to
declared output checks; `feedback-only` grants no revision allowance. Composite
terms select within the revision chain; full selection still compares the
primary quality metric across admitted candidates.

Model training uses a separate contract: iterations bound training jobs,
max_trials bounds training-search evaluations, and max_training_steps bounds
total reserved steps. Sampling seeds default to run.seed and can be explicitly
overridden per recipe. Model execution resources are owned by the configured
trainer/evaluator factories; workflow repeats/workers/timeout fields are refused
for model candidates. The current model controller requires independent
promotion and repair-until-pass. Unsupported scoring, batching or recovery
options fail before backend construction.

## Acceptance and recovery

`acceptance.promotion: disabled` does not construct or load a validation dataset.
`independent` runs the separately configured acceptance binding after the
optimizer session ends. Diana/model adapters retain the protected evaluator
authority and existing promotion guards. A one-instance objective can be
re-evaluated independently; it must not be described as held-out validation.
Other application acceptance bindings own their declared scientific contract.

Run output is private and exclusively locked. Workflow resume requires the same
configuration, factories, runtime, model identities and evidence receipts.
Completed measurements are restored from owner receipts without rerunning
effects. Failed or unresolved execution is never turned into a zero score;
uncertain effects require reconciliation. A failed composition or optimizer preflight
can resume its initializing phase only when no effects have been spent. Sealed
search replay does not require renewed optimizer credentials. Automatic model-training resume is
unsupported and fails before backend construction.

This entry point creates new pipeline runs. Existing consumers and their active
frozen runs continue through their original entry points and recorded source
versions; the new schema does not rewrite old checkpoints or journals.

## Explicit bounded chat optimizer

The optional `alphahebe[bounded-chat]` extra provides `ChatOptimizerConfig` and
`ChatOptimizerSession` in `alphahebe.integrations.providers.bounded_chat`. The optimizer
block can select it explicitly:

```yaml
models:
  optimizer:
    runtime: bounded-chat
    model: local-model
    base_url: http://localhost:8000/v1
    tokenizer_path: /absolute/path/to/local/tokenizer
    context_window: 8192
    max_tokens: 1024
    min_output_tokens: 128
    max_requests: 48
    max_tool_calls: 64
    timeout_seconds: 600
    request_timeout_seconds: 120
```

This runtime requires native prompt and completion token IDs, complete finite
logprobs and a non-thinking tool API compatible with the exact cached tokenizer
and chat template. The native API must normalize typed tool envelopes as
`type`/`function`, with function fields `name`/`description`/`parameters`; generic
parameter dictionaries retain canonical wire order. Native prompt IDs verify this
rendering for every response. It loads no model weights and downloads no tokenizer files.
It sends full skills/tools and lossless JSON tool results. Each request uses at
most the configured output maximum and the exact remaining context. Insufficient
context seals a conversation segment; controller rollover must be configured to
continue, and the controller still enforces progress, revisions and termination.
Budget exhaustion and incomplete responses fail rather than complete a search.

The normal pipeline binds its private `chat-budget.json` to the configuration and
owns its lifetime. Request/tool counters and deadline persist across segments
and process restarts. A missing budget on resume is rejected. Conversation
checkpoints record intent before tool dispatch and results before acknowledgement;
the existing controller journal reconciles committed effects. Direct callers must
supply the same owned `state_path` and `scope`, and set `resume=True` on recovery.
`api_key_env` optionally names a credential environment variable; no credential
value belongs in a recipe or checkpoint. Ambient proxies and automatic retries
are disabled. The enclosing owned worker supplies the hard process deadline.

Numeric fixed jobs accept this explicit configuration and enable their existing
controller rollover, preserving one iteration, six trials, two revisions, 64
controller tool calls and independent promotion. Pi configuration and its SDK
safety/compaction behavior remain unchanged.

`run_numeric_campaign` also accepts `ChatOptimizerConfig` as its explicit
`decision` configuration, independently of its optimizer transport. It uses the
same six improver tools and strict plan submission through `LocalImproverRuntime`,
with its own `decision-budget.json` and single-use decision journal. Status waits
poll only the submitted job; the backend retains budget and promotion authority.
Failed or completed decision journals cannot launch another session. Readback
uses `read_numeric_campaign` without model calls. Transport support alone does
not establish real adaptive acceptance or qualify any training runtime.

The baseline `agent_driven` route can select this existing capability with a
`campaign` block instead of `pipeline`. Its keys are `repository`, `run_id`,
`parent_version_id`, `optimizer`, `decision`, `budget`, and `max_turns` (currently
exactly one for this single-use numeric entry). The repository and parent must
already exist. The two model blocks use the pipeline's Pi/bounded-chat parsers;
they are separate bindings. The campaign exposes every `ImprovementBudget`
counter and admits no training (`training_steps: 0`). These counters account for
submitted jobs; the outer decision session is separately bounded by `max_turns`
and its own transport settings. A campaign is not a general arbitrary-method
launcher and cannot be resumed through the baseline CLI.

Campaign journals bind the original budget, turn limit and absolute wall deadline.
Each decision turn is recorded before dispatch, including failed or unknown calls;
reopening cannot reset counters or extend the deadline. An unresolved turn refuses
continuation. Old journals without a budget binding require read-only reconciliation
and are not silently adopted. Completed terminal decisions can be read after expiry.
New jobs must fit their declared wall cap within the remaining campaign time;
status, cancellation and owned cleanup remain available after expiry. Pi and
bounded-chat receive the remaining deadline at their actual session boundary.
Custom runtimes must support that deadline contract, and diagnostics must expose
a `timeout_s` port before a wall-limited campaign can dispatch them. Mandatory
cleanup may take additional bounded time after execution has stopped.

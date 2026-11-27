> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Baseline configuration and migration

Use `python scripts/run_baseline.py validate --config CONFIG --output NEW_DIR`
to inspect the exact execution contract in `execution-plan.json`. Validation does
not launch a model, container, evaluator or trainer. It checks local source/data
prerequisites where the existing owner requires them. `run` uses the same compiler
and writes the requested configuration, resolved identity and actual result.

The original `--config ... --output ...` invocation remains an alias for `run`.
Original `--harness`, `--model`, `--algorithm`, and `--benchmark` overrides remain
available for historical `alphahebe.baseline-experiment.v1` presets. Their existing
runner, benchmark imports, budgets and training semantics are retained, including
CoDaPO. Do not translate their ComputeBudget keys to unrelated campaign counters.

New `alphahebe.baseline-unified.v1` presets use explicit `method` and `mode`.
`--set PATH=YAML_VALUE` overrides YAML; YAML overrides documented defaults. Duplicate
YAML keys and conflicting declared authorities are errors. Model credentials stay
in environment references. Target model settings belong to `target.model`, native
solver controls to `target.config`, and optimizer reflection to
`internal_models.reflection`. The actual native target runs through Diana.

For unified native optimization, Pi, DeepSeek and OpenCode configuration is checked by
Diana's public validator after budget resolution and before run records or
budget reservations are created. Unknown provider fields and unsupported settings
are rejected. Process targets also require installed executables and a private
process directory; on macOS this performs a bounded ownership capability probe
without target or model work. OpenCode uses its separate versioned pure validation
port; it does not probe or prepare host executables or images during validation.

Native measurement accepts a benchmark or a pair of explicit search and
promotion envelopes. Each envelope uses its explicit sample count when
provided, and a benchmark's explicit count applies to both derived envelopes.
Per-envelope unified sample settings can fill in missing counts. Conflicting
explicit counts are rejected before execution.

GEPA, TextGrad and SkillOpt edit only `artifact.prompt`. Meta-Harness replaces its
single allowlisted `artifact.source.entrypoint` within the clean pinned workspace.
AFlow edits only `optimizer.mutable_paths` accepted by its existing configuration
adapter; `artifact.kind: workflow` does not enable arbitrary topology editing.
Unsupported artifact constraints and scheduling controls are rejected. Native
outer limits belong to `run_budget`; campaign limits belong to `campaign.budget`. `optimizer.engine` is validated by its native
algorithm owner; algorithms are not replaced by a generic agent loop.

TextGrad/SkillOpt currently require one public search problem with one sample.
Their forward graph consumes the actual Diana answer. The distinct promotion
envelope remains controller-owned and inaccessible to the optimizer. This route
rejects resume before execution; it does not attempt to serialize TextGrad graphs
or pretend the upstream SkillOpt checkpoint restores Diana history.

Native prompt budget units are method sampler invocations (`solver_calls`),
verifier calls (`target_measurements`), reflection calls, per-completion token cap
and method wall deadline. They map to the existing ComputeBudget. They are not
physical model-tool calls inside a target episode and are not an outer campaign
cap. Set episode controls on the solver independently. Search `max_trials` bounds
full search envelopes; independent promotion is additional work. TextGrad/SkillOpt
charge the initial bridge observation against the method capacity. Explicit null
cannot disable native hard limits. Other routes retain their own existing limits.

Agent-driven mode selects exactly one existing `pipeline` or `campaign` owner.
The `pipeline` parser owns model, mutation, search and session controls. Do not also supply target/search/budget
blocks; the compiler refuses parallel authorities. The pipeline's existing run
output and resume semantics remain authoritative.

Offline DPO consumes an explicitly prepared **parquet file**, not a cache directory.
`training.preference_data` names source rows; `training.reference_cache` names the
cached rows and adjacent `.refmeta.json`; `reference_model` and optional immutable
`reference_revision` must match metadata. The adapter checks row/cache identity,
composes the packaged DPO recipe and calls `backends.verl.offline.off_policy.main_entry`.
There is no preference sampler. Run this route through the existing distributed
launcher with one rank: `python -m torch.distributed.run --standalone
--nproc-per-node=1 scripts/run_baseline.py run --config CONFIG --output NEW_DIR`.
A plain Python invocation and multi-rank publication fail preflight. An exclusive
dispatch marker prevents silent retraining after unknown outcomes; use a fresh
output, and verify each new Hugging Face checkpoint with the existing loader. CUDA/runtime/checkpoint-consumption qualification
remains tracked in #54 and is skipped on the requested Mac-only profile.

The examples are configuration templates requiring local model, provider, source,
and data assets. A template is not runtime acceptance. The approved Diana provider
supports trusted native process execution on macOS after a fail-closed capability
probe. Seatbelt labels track descendants across fork, exec, detachment and parent
exit; they provide process lifecycle ownership, not filesystem or data isolation.
Use the actual installed Node/Python/compiler executable: Apple developer shims
such as `xcrun` are unsupported inside this labelled process. Private macOS APIs
may be unavailable on other OS versions or in nested sandboxes, where launch is
refused. Linux/container and NVIDIA tests remain excluded for this delivery.
This native-host support does not establish ALE improvement or all-host closure.

## Independent configuration owners

`target.config` retains solver episode controls. Reflection request settings are
independent in `internal_models.reflection`; their explicit token cap is not
silently replaced by the default method token cap. An explicitly declared
`budgets.output_tokens` (or `optimizer.budget.max_tokens`) remains a shared upper
ceiling for solver and reflection completions. `optimizer.reflection` is an
exclusive alternative binding, never merged with `internal_models.reflection`.
GEPA's `optimizer.engine` reaches the native options validator before execution,
including ComBEE, objective/background, candidate selection, cache and evaluation
settings. Its complete-envelope workflow still excludes parallel metric calls,
external checkpoints and adaptive ComBEE requiring those checkpoints.

`measurement.concurrency` maps to Diana `max_concurrent` for actual target samples;
`measurement.timeout_seconds` maps to the full evaluation-envelope deadline.
Per-envelope and benchmark bindings remain available. A different explicit value
at two authorities is rejected. A null envelope timeout disables only that owner;
an outer run deadline, if supplied, still applies. `target.image_env` resolves
through the same canonical container image owner as historical baseline YAML.

`run_budget` controls a complete native optimization run independently of the
method's `budgets`/`ComputeBudget`. Its counters are `search_measurements`,
`promotion_measurements`, `reflection_calls`, `proposer_calls`, and `diagnostics`;
`wall_seconds` sets a persistent outer deadline. Omitted/null outer caps are
unlimited and never disable method or solver limits. Search/promotion units are
maximum target sample attempts: frozen task count × samples × (`task_retries` + 1),
not model/tool calls inside a target episode. With a run budget, omitted provider
`task_retries` is explicitly fixed to zero in both execution envelopes. Without a
run budget, historical retry behavior is unchanged. Preflight checks the capacity
needed for initial search and independent incumbent/candidate promotion. Failures
and unknown outcomes do not refund dispatched capacity; resume retains identities,
reservations and the original deadline. AdaMAST diagnosis with a finite outer
wall cap is rejected until that provider offers a cancellable deadline port.

`campaign` exposes the existing numeric capability over an already recorded
repository/run/parent, with separate `optimizer`, `decision`, and `budget` bindings.
See `tests/fixtures/legacy_examples/method_templates/numeric_campaign.yaml`. Its typed `ImprovementBudget` exposes
improver/diagnostic/optimizer/target/training counters and a hard campaign deadline.
The numeric capability does not support training, and its single-use decision
runtime currently accepts `max_turns: 1` only. It is not a generic native target
campaign. The baseline command refuses campaign resume, conflicting pipeline or
outer control blocks, and unsupported settings before dispatch.

Native target settings in `target.config` are forwarded to Diana's public harness
configuration. Pi process execution uses `pi_bin` and `process_root`; its reasoning
setting is `reasoning`. The independent optimizer Pi SDK uses `thinking_level`.
Replace the templates' absolute executable/root placeholders with an installed
executable and an owned directory with mode `0700`. Pure configuration compilation
does not probe the host. The public `validate` and `run` commands then preflight
Pi/DeepSeek paths and native platform capability before creating run records;
Diana repeats validation at runtime setup before launching a target solve.
Native macOS is supported; the ALE
templates still require the benchmark's real assets for acceptance.

## OpenCode runtime and image migration

OpenCode has its own configuration owner. Unified `target.runtime: process` maps
to `target.config.controller_mode: host`; `docker` and `podman` map to the matching
controller mode. `target.runtime: diana` leaves the canonical provider settings
unchanged (generic CLI defaults to host). Its specialized SWE-bench runtime is
`target.config.runtime: swebench_container`, not a generic process/container mode.
Conflicting explicit runtime authorities are rejected.

`target.image` / `target.image_env` bind OpenCode's `controller_image`; host mode
rejects an image instead of ignoring it. A canonical `controller_image` or
`prepared_runtime` receipt is an alternative authority and cannot be combined
with another image binding. Pi/DeepSeek retain their existing image semantics.
A host OpenCode target no longer needs an unused image environment variable.

Legacy raw `harness.config` must use OpenCode's canonical fields. Previously
ignored `runtime: process`, `image`, `presence_penalty`, unknown fields and
mode-inapplicable settings now fail explicitly. Public validation checks types,
model aliases, context/output limits, memory controls, markdown/proxy conflicts
and prepared software receipts before run outputs, budget reservation or model
work. This also applies to legacy control-arm validation. Pure configuration
acceptance does not certify an OpenCode installation or execute a container.

For OpenCode, `target.model.name` remains the literal serving model ID, including
any organization/name slash. Hebe binds its CLI selector as `custom/<model ID>`
and fixes `model_name` to that ID, so an ambient `OPENAI_MODEL_NAME` cannot replace
the experiment model. Explicit model aliases must agree.

## Offline DPO batch and cache controls

`training.train_batch_size` counts preference **pairs**. `training.micro_batch_size`
counts the flattened chosen/rejected **sequences**, must be positive and even,
and must divide twice the pair batch size in this single-rank baseline route.
The old example's microbatch of one was accepted by the baseline parser but
rejected by the actual DPO trainer. The example now requests one pair and two
sequences explicitly. A dataset that cannot fill a global pair batch is rejected
before dispatch, because the native loader drops incomplete batches.
The epoch budget must provide at least `total_steps` complete pair batches:
`total_epochs * floor(preference_rows / train_batch_size) >= total_steps`.
Otherwise the native loop can finish without its required final checkpoint;
preflight now rejects that configuration before training.

The baseline now forwards `label_smoothing`, `reference_free`, `train_batch_size`,
`total_epochs`, `max_length`, `truncation`, the four preference column keys,
`num_workers`, `save_freq`, and `max_checkpoints` to the existing native recipe.
`apply_chat_template_kwargs` is a declared mapping forwarded to the native data
owner; reserved tokenizer arguments cannot be overridden. Its finite JSON values
must match the prepared reference cache, including boolean versus numeric types.
The option ledger names each consumer and default. `save_freq` accepts `-1`, a
positive update interval or `after_each_epoch`; `max_checkpoints: null` retains
all checkpoints. Output directories, required HF exports and no-resume behavior
remain owned by the public baseline command.

`training.seed` is an integer in `[0, 2**32)`. It binds both trainer and engine
seeds, initializes Python, NumPy and Torch before native model construction, and
sets the DPO distributed sampler seed. A seed recorded only in `trainer.seed`
previously left the native sampler at its default and did not initialize model
randomness. CPU regressions exercise equal/different seeds against actual native
trainer setup and sampler ordering while replacing model allocation; they do not
claim GPU numerical determinism.

Cache row identity and reference identity remain mandatory, including when
`reference_free: true` selects the native reference-free objective. Changing
tokenization length, truncation, template arguments or preference columns requires a matching
prepared cache; validation does not silently reuse incompatible reference logps.
These controls preserve the existing verl implementation and do not create a Mac
Metal DPO backend.

Hebe #54 records accepted Mac Metal DPO-to-HF-to-MPS-SFT evidence for its
recorded implementation. The unified baseline's pinned verl route requires an
accelerator platform. On macOS, `validate` composes its configuration and the
reference preparation command computes real CPU log probabilities. `run` stops
before writing a dispatch receipt because the pinned runtime selects CUDA/NCCL
when it finds no supported local accelerator.

## Native Mac target execution

`tests/fixtures/legacy_examples/method_templates/smoke_opencode.yaml` and `smoke_deepseek.yaml` use the same
public GEPA entrypoint with separate search/promotion arithmetic tasks and
explicit bounded budgets. Replace executable/workspace placeholders with the
pinned local installations, set `OPENAI_API_KEY` for the declared endpoint, and
use a fresh output directory. These are engineering checks, not effectiveness
experiments or a protected-data qualification for unrestricted host tools.

Native macOS DeepSeek now requires `target.config.shell_mode: subprocess`.
The pinned SDK's persistent shell invokes setuid `/bin/ps`, which cannot run
inside the owned macOS execution boundary. The explicit profile uses the SDK's
official subprocess shell plugins; shell state does not persist across tool
calls. `request_retries: 0` disables request retries and `stream_idle_timeout`
sets the stream idle limit in seconds. Omission preserves SDK defaults; the
task deadline still bounds the entire invocation. These settings do not change
Hebe reflection retries or replenish outer-run budgets.

OpenCode sampling/output settings now reach its native model request options.
`streaming: false`, a nonempty `variant`, and non-null `input_limit` are rejected
because this CLI path does not enforce them. Agent Markdown cannot override
model or request settings. Its selected agent must be enabled and have mode
`primary` or `all`; frontmatter `name` and `prompt` are rejected because the CLI
can otherwise fall back or ignore those values. Configure the name through
`agent` and put agent instructions in the Markdown body. Path-backed Markdown
is read, validated and frozen during setup. Use `steps` (or its native `maxSteps`
alias) for the agent step bound, and configure tools through one permission
authority. Existing host OpenCode `OPENCODE_*` overrides and host state are
excluded from each owned invocation.

For Qwen-compatible reflection endpoints, use
`internal_models.reflection.enable_thinking: false` to send the endpoint's
`chat_template_kwargs.enable_thinking` control. This is mutually exclusive with
`reasoning_effort`; omission preserves the provider default. The first real Mac
qualification observed reasoning tokens even when the service received
`reasoning_effort: none`, so those request fields are not interchangeable across
providers. The chosen control is bound into run identity. Provider-reported
usage, when present, is retained with each observed reflection response;
missing usage remains unavailable rather than becoming a measured zero.

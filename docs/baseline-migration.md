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

Native measurement accepts a benchmark or a pair of explicit search and
promotion envelopes. Each envelope uses its explicit sample count when
provided, and a benchmark's explicit count applies to both derived envelopes.
Per-envelope unified sample settings can fill in missing counts. Conflicting
explicit counts are rejected before execution.

GEPA, TextGrad and SkillOpt edit only `artifact.prompt`. Meta-Harness replaces its
single allowlisted `artifact.source.entrypoint` within the clean pinned workspace.
AFlow edits only `optimizer.mutable_paths` accepted by its existing configuration
adapter; `artifact.kind: workflow` does not enable arbitrary topology editing.
Unsupported constraints, campaign counters and scheduling controls are rejected,
not accepted as inert settings. `optimizer.engine` is validated by its native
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

Agent-driven mode embeds the existing `pipeline` schema, whose parser owns model,
mutation, search and session controls. Do not also supply target/search/budget
blocks; the compiler refuses parallel authorities. The pipeline's existing run
output and resume semantics remain authoritative.

Offline DPO consumes an explicitly prepared **parquet file**, not a cache directory.
`training.preference_data` names source rows; `training.reference_cache` names the
cached rows and adjacent `.refmeta.json`; `reference_model` and optional immutable
`reference_revision` must match metadata. The adapter checks row/cache identity,
composes the packaged DPO recipe and calls `backends.verl.off_policy.main_entry`.
There is no preference sampler. Run this route through the existing distributed
launcher with one rank: `python -m torch.distributed.run --standalone
--nproc-per-node=1 scripts/run_baseline.py run --config CONFIG --output NEW_DIR`.
A plain Python invocation and multi-rank publication fail preflight. An exclusive
dispatch marker prevents silent retraining after unknown outcomes; use a fresh
output, and verify each new Hugging Face checkpoint with the existing loader. CUDA/runtime/checkpoint-consumption qualification
remains tracked in #54 and is skipped on the requested Mac-only profile.

The examples are configuration templates requiring local model, provider, source,
and data assets. A template is not runtime acceptance. The current approved Diana
provider rejects native process execution on macOS because detached-process cleanup
is Linux-only; Linux/container tests are explicitly excluded for this delivery.
Therefore none of these new bridges establishes ALE improvement or all-host closure.

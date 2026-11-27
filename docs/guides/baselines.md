# Unified experiment configuration

New experiments use `schema: alphahebe.baseline-unified.v1` and an explicit
`method` and `mode`. The canonical compiler is
`alphahebe.workflows.baselines.unified.compile_config`; the command entry is
`scripts/run_baseline.py`. The [Quickstart](quickstart.md) uses the distributed
scripts with embedded recipes; [field ownership](../reference/configuration.md)
also applies to caller-supplied files used directly with the generic CLI.

```bash
python scripts/run_baseline.py validate --config experiment.yaml --output runs/plan-001
python scripts/run_baseline.py run --config experiment.yaml --output runs/run-001
```

`validate` writes the execution plan without launching a target/model experiment.
Selected providers may inspect local assets and probe native process ownership.
`run` uses the same compiler and dispatches the selected implementation. Use
distinct fresh directories for independent runs.

## One owner per setting

- `target.model` binds the solver model and credential reference; `target.config`
  owns native episode limits and harness-specific settings.
- `artifact` declares prompt, workflow, source or checkpoint material.
- `internal_models` binds reflection/proposal transports. They do not inherit an
  arbitrary solver budget merely because both roles use the same endpoint.
- `optimizer` contains method-specific options; `search` bounds search iteration
  and trial requests. See [text methods](text-optimization.md).
- `measurement` declares a benchmark or explicit search/promotion envelopes.
  Protected promotion evidence must not become optimizer feedback.
- `run_budget` limits admitted outer effects. Method budgets and target episode
  limits remain distinct; none of these counters denotes a complete benchmark.

`--set PATH=YAML_VALUE` overrides the source configuration. Task launchers append
their method selection after caller overrides; deployment and task selection
follow each script's explicit parameters. Unknown keys,
conflicting configuration authorities and invalid explicit null limits are
rejected. Inspect the resolved plan instead of relying on implicit defaults.

## Route-specific constraints

GEPA/TextGrad/SkillOpt edit a prompt; Meta-Harness edits the declared source
entrypoint in an independent clean workspace; AFlow edits only admitted mutable
workflow paths. TextGrad/SkillOpt's current Diana bridge requires one public
search problem and one sample and rejects resume.

`agent_driven` selects exactly one pipeline or campaign owner. Do not also supply
parallel native target/search/budget authorities. Model training routes require
the selected backend's data, checkpoint, native runtime and device admission;
the presence of a method name does not imply a universal training CLI.

The older `alphahebe.baseline-experiment.v1` schema remains an implementation
compatibility path. This manual does not redistribute old presets or reinterpret
their budgets as unified campaign counters. Retain the original configuration
and code for historical runs.

## Interpret results

Separate candidate failures, infrastructure errors, valid scores and promotion
decisions. A retained baseline can be correct; it does not establish improvement.
Keep selected and rejected model exports distinct. Provider-omitted usage is not
a measured zero. Actual iteration count, task/sample coverage and evidence
validity must come from run records, not a requested budget.

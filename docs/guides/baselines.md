# Unified experiment configuration

Use `schema: alphahebe.baseline-unified.v1` with explicit `method` and `mode`.
`alphahebe.workflows.baselines.unified.compile_config` compiles the recipe;
`scripts/run_baseline.py` validates or runs it:

```bash
python scripts/run_baseline.py validate --config experiment.yaml --output runs/plan-001
python scripts/run_baseline.py run --config experiment.yaml --output runs/run-001
```

`validate` writes a plan without dispatching the target/model; provider validation
may inspect assets or native process ownership. `run` dispatches the selected
method. Use fresh output directories for independent runs.

## Settings

The [configuration reference](../reference/configuration.md) lists field owners
and budget semantics. `--set PATH=YAML_VALUE` overrides a recipe. Unknown keys,
duplicate or conflicting authorities and invalid explicit null limits are rejected.
Inspect the resolved plan before running.

[Task launchers](quickstart.md) embed recipes instead of reading external config
files. Their method selection follows caller overrides; deployment and task
selection use each script's parameters.

## Supported routes

- GEPA/TextGrad/SkillOpt edit prompts. TextGrad/SkillOpt's current Diana bridge
  requires one public search problem, one sample and no resume.
- Meta-Harness edits a declared entrypoint in an independent clean workspace.
  AFlow edits only allowed workflow paths.
- `agent_driven` requires exactly one pipeline or campaign owner, without
  competing target/search/budget declarations.
- Training requires the selected backend's data, checkpoint and native runtime;
  method names do not imply a universal training CLI.

Keep original configurations and code for legacy
`alphahebe.baseline-experiment.v1` runs. That compatibility path does not translate
old budgets into unified campaign counters.

## Results

Read a unified run's report without starting another experiment:

```bash
python -I scripts/run_baseline.py report --output runs/run-001
```

This reads `experiment.json`; [output files](quickstart.md#find-the-results) also
record the resolved recipe and execution settings. Separate candidate failures,
infrastructure errors, valid scores and independent promotion. Retaining the
baseline does not show improvement; missing provider usage does not mean zero.
See [validation](../reference/validation.md) and [recovery](history-and-recovery.md).

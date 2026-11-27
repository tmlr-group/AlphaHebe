# Configure and validate an experiment

First satisfy [installation](installation.md). Until a public dependency
combination is released, these steps require a supplied verified environment;
they are not a public one-command installation claim.

The current examples are thin shell launchers. They select a task and method and
delegate to `scripts/run_baseline.py`; they provide no model, optimizer loop,
checkpoint, credential or hidden experiment preset.

## Inspect the launcher

From the matching source tree or unpacked source distribution:

```bash
bash examples/ale_bench/run_gepa.sh --help
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh --help
```

Help needs no model endpoint or task assets. It does not validate an installation
or demonstrate an optimization run.

## Write your configuration

Save the following structural example as `experiment.yaml`. Replace the model
name, endpoint and executable/workspace placeholders with your deployment. These
small limits illustrate ownership; they are not a qualified scientific setting
or a promise that a difficult task finishes within them.

```yaml
schema: alphahebe.baseline-unified.v1
mode: optimization
method: gepa
target:
  harness: pi
  runtime: process
  model:
    name: your-model
    api_base: http://127.0.0.1:8000/v1
    api_key_env: MODEL_API_KEY
  config:
    pi_bin: /absolute/path/to/pi
    process_root: /absolute/path/to/private-process-root
    max_tokens: 2048
    timeout: 120
artifact:
  kind: prompt
  prompt: Solve the task and return the required final artifact.
internal_models:
  reflection:
    model: your-model
    base_url: http://127.0.0.1:8000/v1
    max_tokens: 2048
search:
  iterations: 1
  max_trials: 8
measurement:
  benchmark:
    name: ale_bench
    config:
      problem_ids: [ahc027]
    scorer_config:
      public_num_seeds: 1
      private_num_seeds: 1
budgets:
  solver_calls: 6
  target_measurements: 6
  reflection_calls: 4
  wall_seconds: 600
  output_tokens: 2048
run_budget:
  search_measurements: 16
  promotion_measurements: 2
  reflection_calls: 16
  wall_seconds: 900
```

Supply the target credential through `MODEL_API_KEY`; configure reflection
authentication through the reflection transport's `OPENAI_API_KEY` environment
variable (or its explicitly configured credential binding). Never put key values in a committed recipe. The [configuration
reference](../reference/configuration.md) explains independent limits and the
[integration guide](integration.md) lists executable and provider prerequisites.

## Validate before dispatch

```bash
ALE_TASK=ahc027 PYTHON="$VIRTUAL_ENV/bin/python"   bash examples/ale_bench/run_gepa.sh validate   --config experiment.yaml --output runs/plan-001
```

Read `execution-plan.json` and verify the task, artifact, endpoint identities and
budgets. Validation can check local prerequisites and native ownership
capabilities; it does not perform target/model optimization. A successful plan
is not runtime acceptance. Supply ALE's upstream tasks and official judge before
execution.

Once validation succeeds and resources are authorized, use a fresh run directory:

```bash
ALE_TASK=ahc027 PYTHON="$VIRTUAL_ENV/bin/python"   bash examples/ale_bench/run_gepa.sh run   --config experiment.yaml --output runs/experiment-001
```

Keep the resolved configuration, original environment, history and private
journals. Inspect actual results rather than assuming the requested iteration
count completed. Follow [recovery](history-and-recovery.md) before using `--resume`.
For SkyDiscover and other methods, use [benchmark launchers](benchmarks.md) and
[text optimization](text-optimization.md); they have different artifact and
upstream requirements.

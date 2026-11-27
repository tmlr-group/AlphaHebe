# Run text optimization examples

Every `examples/**/run_<method>.sh` is self-contained. Edit the parameters and embedded recipe in that script, or override its environment variables. No external `--config` is required. Scripts feed their recipe to the existing unified CLI over stdin; no YAML file is generated in the checkout.

A verified public provider combination is still pending. Obtain a qualified environment
as described in [installation](installation.md), then install the pinned Pi runtime and task dependencies first. Defaults use the existing local model endpoint `http://127.0.0.1:18952/v1` and serving name `qwen3.8-27b-fp8`; they do not start or download a model.

## Direct commands

```bash
# ALE defaults to ahc027. Start with configuration validation.
PYTHON=/absolute/env/bin/python PI_BIN=/absolute/path/to/pi \
  bash examples/ale_bench/run_gepa.sh validate

# Run with script defaults after preparing dependencies and the model endpoint.
bash examples/ale_bench/run_gepa.sh

# Select a SkyDiscover task by its directory.
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

ALE provides GEPA, Meta-Harness and naive. Each of `circle_packing`, `third_autocorr_ineq` and `sums_diffs_finite_sets` provides GEPA, Meta-Harness, TextGrad, SkillOpt, AFlow and naive: 21 scripts total. AFlow also requires `AFLOW_ROOT` to name its pinned upstream checkout. The SkyDiscover catalog requires its clean upstream revision `700711ec4c37d0be677456f66d38461310c0bcf8`.

## Parameters in the shell

The script contains the target, artifact, benchmark/scorer and method settings, including explicit generation, optimization and measurement budgets. Defaults use two optimizer iterations, twelve maximum trials, 8,192 solver output tokens, 600 seconds per solver session and one measurement sample. These are new standalone recipes, not the retired matched experiments.

| Variable | Purpose |
| --- | --- |
| `MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` | Serving name, endpoint and credential; only the credential's environment-variable name enters the recipe |
| `PYTHON`, `PI_BIN` | Installed Hebe environment and pinned Pi executable |
| `ALE_TASK` | ALE problem, default `ahc027` |
| `SKYDISCOVER_ROOT`, `AFLOW_ROOT` | Prepared pinned upstream checkouts for the selected route |
| `ITERATIONS`, `MAX_TRIALS`, `MAX_TOKENS`, `SOLVER_TIMEOUT`, `MAX_TURNS`, `MAX_TOOL_CALLS` | Method iterations/trials and solver session limits |
| `WORK_ROOT`, `OUTPUT` | Runtime workspace and output; defaults live under the system temporary directory with a unique run name |
| `HARNESS_WORKSPACE` | Optional existing clean Meta-Harness seed repository; absent seeds are initialized from the inline no-op Pi extension outside the checkout |

`--set PATH=VALUE` remains available for explicit unified-configuration overrides. `validate` checks configuration and may write its resolved plan or initialize the Meta-Harness seed; it never dispatches a model or evaluator. All scripts support `--help` without deployment inputs. Generic optimization methods retain their existing `--resume` identity checks; set `OUTPUT` and use the same parameters and source for continuation.

## Fixed harness solution evolution

All four tasks have `run_naive.sh`. The fixed Pi harness receives the task's starting program, then the best valid solution and its public score for subsequent rounds. Invalid initial solutions still receive public feedback on the next attempt. It changes solutions only; prompts, tools and harness source are not optimized.

```bash
# Fixed Pi-only (default), 18 sequential solution attempts per task.
bash examples/ale_bench/run_naive.sh

# Fixed Apollo tools + Pi. The provider is isolated in its own wheel environment.
HARNESS_BACKEND=apollo_pi APOLLO_PYTHON=/absolute/apollo/bin/python \
APOLLO_PACKAGE_SHA256=MEASURED_APPROVED_PACKAGE_DIGEST \
  bash examples/ale_bench/run_naive.sh
```

The same two modes work for each mathematics subdirectory. `SOLUTION_ROUNDS` sets the attempt count. The existing task statement/upstream assets supply task rules; the task scorer supplies rewards. Search uses public/training evaluation; the selected solution receives one final audit, which never returns to search or reranks the candidates. The mathematics tasks may use the same objective in both modes: this audit is not a claim of held-out generalization.

Install `alphahebe[apollo-tools]` in the Hebe environment and the `[mcp]` extra in the separate Apollo environment before selecting that mode. Apollo mode grants the selected public workspace tools, enforces the configured per-attempt call limit (sixteen by default) and checks the closed session receipt. Its package bytes and Core wheel are measured before use. It never falls back to Pi-only. Each run requires a fresh output directory. Naive does not accept `--resume`, repeated samples, concurrent tasks or the baseline worker's outer timeout; native solver/scorer deadlines and the explicit round count own its bounds. Round responses and public scores are retained privately, with a final report.

Historical matched protocols and specialized checkpoint recovery remain retired.
Retain their original environments and immutable outputs for historical continuation.
See [recovery](history-and-recovery.md) and [validation scope](../reference/validation.md).

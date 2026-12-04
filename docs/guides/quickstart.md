# Quickstart

Run from the root of the matching source tree or unpacked sdist, with
[providers](installation.md), pinned Pi, task assets and a model endpoint prepared.
Each launcher embeds its recipe; use environment variables or `--set`, not `--config`.

## Direct commands

For authenticated endpoints, set `OPENAI_API_KEY` in this shell. Choose a fresh
`OUTPUT` for each independent run.

```bash
# Replace these values with your installed environment and serving configuration.
export PYTHON=/absolute/env/bin/python
export PI_BIN=/absolute/path/to/pi
export MODEL=your-served-model
export OPENAI_BASE_URL=https://your-model-service.example/v1
export WORK_ROOT="$PWD/runs"
export OUTPUT="$WORK_ROOT/ale-gepa-001"

# ALE defaults to ahc027. Validate, then run in the same shell.
bash examples/ale_bench/run_gepa.sh validate
bash examples/ale_bench/run_gepa.sh
"$PYTHON" -I scripts/run_baseline.py report --output "$OUTPUT"
```

The example retains results under `runs/`; without overrides, scripts use unique
directories in temporary storage.

To switch to SkyDiscover, select a task launcher and a new output directory:

```bash
OUTPUT="$WORK_ROOT/circle-gepa-001" \
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh
```

ALE supports GEPA, Meta-Harness and naive. The original three SkyDiscover example
directories also include TextGrad, SkillOpt and AFlow. All eight main math tasks
now have formal Meta-Harness launchers: 100 sequential solves in ten blocks;
ALE Meta-Harness uses 30 solves in ten blocks. These launchers default to
`validate` and require `PI_IMAGE`, the solver endpoint and local Codex bridge descriptor; see
[formal same-task evolution](benchmarks.md#formal-same-task-evolution).
Engineering task directories `examples/terminal-bench/` and
`examples/swe-bench/` each provide Fixed, Meta-Harness and frozen TTHE launchers;
see [engineering inputs](benchmarks.md#engineering-task-inputs).
See [task assets and scoring](benchmarks.md#task-assets-and-scoring) for upstream pins.

## Find the results

For the ALE run above, inspect `$OUTPUT`:

| File | Contents |
| --- | --- |
| `resolved-plan.json` | Resolved unified recipe |
| `execution-plan.json` | Settings passed to the selected runner |
| `experiment.json` | Final run report, also printed by the `report` command |

Validation writes plans, without producing scores. Check the report's measurements
and selected result; keep the whole output directory for supported [resumes](history-and-recovery.md).

## Parameters in the shell

Optimization recipes use these defaults; naive settings follow below.

| Default | Value |
| --- | --- |
| Model / endpoint | `qwen3.8-27b-fp8` / `http://127.0.0.1:18952/v1` |
| Optimization | 2 iterations, 12 maximum trials, 1 measurement sample |
| Solver session | 8,192 output tokens, 600 seconds, 18 turns, 16 tool calls |
| Reflection | 2,048 output tokens, configured separately |

The scripts use an existing endpoint; they do not download or serve a model.

| Variable | Purpose |
| --- | --- |
| `MODEL`, `OPENAI_BASE_URL`, `OPENAI_API_KEY` | Serving name, endpoint and credential; only the credential's environment-variable name enters the recipe |
| `PYTHON`, `PI_BIN` | Installed Hebe environment and pinned Pi executable |
| `ALE_TASK` | ALE problem, default `ahc027` |
| `SKYDISCOVER_ROOT`, `AFLOW_ROOT` | Prepared pinned upstream checkouts for the selected route |
| `ITERATIONS`, `MAX_TRIALS`, `MAX_TOKENS`, `SOLVER_TIMEOUT`, `MAX_TURNS`, `MAX_TOOL_CALLS` | Method iterations/trials and solver session limits |
| `WORK_ROOT`, `OUTPUT` | Runtime workspace and output; defaults live under the system temporary directory with a unique run name |
| `HARNESS_WORKSPACE` | Optional existing clean Meta-Harness seed repository; absent seeds are initialized from the inline no-op Pi extension outside the checkout |

`--set PATH=VALUE` overrides unified fields. `MAX_TOKENS` changes the solver limit;
see [budget ownership](../reference/configuration.md) for other caps.
`validate` may write a plan or initialize a Meta-Harness seed but dispatches no
model/evaluator. `--help` needs no deployment inputs.

## Fixed harness solution evolution

Each task has `run_naive.sh`: Pi edits solutions while the harness stays fixed.
Later rounds receive the best valid solution and public feedback; an invalid
initial solution still receives feedback for the next attempt.

```bash
# Fixed Pi-only (default), 18 sequential solution attempts per task.
OUTPUT="$WORK_ROOT/ale-naive-001" bash examples/ale_bench/run_naive.sh

# Fixed Apollo tools + Pi. The provider is isolated in its own wheel environment.
OUTPUT="$WORK_ROOT/ale-apollo-pi-001" \
HARNESS_BACKEND=apollo_pi APOLLO_PYTHON=/absolute/apollo/bin/python \
APOLLO_PACKAGE_SHA256=MEASURED_APPROVED_PACKAGE_DIGEST \
  bash examples/ale_bench/run_naive.sh
```

- `SOLUTION_ROUNDS` defaults to 18 sequential attempts. Use a fresh output directory.
- The selected solution receives one final audit, never fed back to search or
  used to rerank candidates. Mathematics audits can share the search objective
  and therefore do not establish held-out generalization.
- `apollo_pi` requires Hebe's `apollo-tools` extra and a separate measured Apollo
  wheel environment with its `mcp` extra. It checks tool limits and the closed
  session receipt; it never falls back to Pi-only.
- Naive has no resume, repeated samples, task concurrency or baseline-worker
  outer timeout. Native solver/scorer deadlines and the round count bound the run.
  Round responses, scores and the final report are retained privately.

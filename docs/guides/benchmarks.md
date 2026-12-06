# Benchmark launchers

Launchers are grouped by task, with one script per method. They embed or generate
unified recipes, accepting environment variables and `--set` overrides. They
reject external `--config`; file-based recipes use the generic CLI.
See [Quickstart](quickstart.md) for commands, defaults and fixed-solution modes.

| Task family | Launchers |
| --- | --- |
| `examples/ale_bench` | `gepa`, `meta_harness`, `naive`, `fixed_opencode` |
| `examples/skydiscover_math_optimization/circle_packing` | `gepa`, `meta_harness`, `textgrad`, `skillopt`, `aflow`, `naive` |
| `.../third_autocorr_ineq`, `.../sums_diffs_finite_sets` | The same six methods for each task |
| `.../circle_packing_rect`, `.../heilbronn_triangle`, `.../heilbronn_convex/13`, `.../minimizing_max_min_dist/2`, `.../minimizing_max_min_dist/3`, `.../signal_processing` | `meta_harness` |
| `examples/skydiscover_math_optimization` | parameterized `fixed_opencode` |
| `examples/terminal-bench` | `fixed`, `meta_harness`, `tthe_frozen`, `skillopt` |
| `examples/swe-bench` | `fixed`, `meta_harness`, `tthe_frozen`, `skillopt` |

Every launcher calls `scripts/run_baseline.py`. The eight main math tasks and
ALE `run_meta_harness.sh` generate formal same-task recipes and default to
`validate`. They use GPT-6.1-Terra medium through Codex. The older
`sums_diffs_finite_sets` example retains its small recipe and selectable
structured-chat/Codex proposer. Solver `MODEL` and `OPENAI_BASE_URL` bindings
remain independent of the proposer.

```bash
PI_IMAGE='sha256:<installed-pi-1.5.0-image-digest>' \
OPENAI_BASE_URL=https://solver.example/v1 CODEX_BRIDGE_CONFIG_JSON=/absolute/bridge.json \
  bash examples/ale_bench/run_meta_harness.sh validate
```

The local Codex bridge uses the existing Mac login and a separate tunnel
capability (`CODEX_BRIDGE_TOKEN`). It enforces 32 upstream requests; generated
output above 65,536 tokens is measured and rejected after the response, including
reasoning, delivery and retries. Context and compaction keep native defaults.
See [local setup](integration.md#local-codex-login-and-server-handoff).
The legacy structured-chat example can use `PROPOSER_MODEL`
and `PROPOSER_BASE_URL`; otherwise it retains the solver model and endpoint.

## Solver budget notices

All 33 task/method Bash recipes set `target.config.token_budget_notice: true`
and `target.config.context_window: 131072`. These settings are visible beside
the other experiment parameters in each script, and are applied after any
external `SOLVER_CONFIG_JSON`. Explicit `--set` overrides remain available.

Diana counts the provider-rendered input through the selected endpoint's
`/tokenize` route and adds a request-local notice with the context window,
pre-notice input and remaining tokens, and the requested response cap.
It recounts the input including the notice before enforcing the actual cap.
The notice refreshes after tool results and compaction; it is not accumulated
in the solver's saved conversation. Existing fixed response caps stay fixed;
the formal Qwen remaining-context profile retains its original output rule.
Solve, tool and proposer allowances are unchanged.

The selected endpoint must implement the compatible tokenizer contract.
Failures stop generation rather than supplying an estimated remaining budget.
Explicit `false` disables this policy, including the earlier Pi runtime's
trailing budget notice; omission in older configurations preserves their
original behavior. Content-free counts and effective response caps are saved
in Diana's `solver-token-budget.jsonl`.

Installing a new provider does not modify frozen workers. Owned queues must
bind the qualified source/wheel and applicable Pi image in a separate version,
then apply the prompt change at a recorded safe boundary. Retain original
attempts and consumed solve/proposal slots. Completed historical results keep
their original prompt identity and must not be relabelled or rerun merely to
claim deployment coverage.

## Formal same-task evolution

| Track | Harness blocks | Sequential solves / block | Maximum solves | Tools / solve |
| --- | ---: | ---: | ---: | ---: |
| Eight main math tasks | 10 | 10 | 100 | 16 |
| Each ALE problem | 10 | 3 | 30 | 32 |

The initial harness occupies the first block; at most nine proposals follow.
Invalid/duplicate proposals consume their slots without refill, so actual solves
can be lower than the maximum. Each run handles one task and one experiment seed.
Set `SEED` explicitly and retain the resolved plan.

Math restarts each harness block from the pinned original program. Each round
receives the best valid program in that block and its public score/correctness.
Every solve goes through Diana's original SkyDiscover scorer. Failed candidate
outputs consume solve slots; infrastructure failures stop the run with retained
receipts rather than becoming low scores or triggering implicit retries.
The report includes every solve, a best-so-far curve, solver elapsed time, and
the exact selected solver answer. No extra solver run is used for selection.
This is same-task optimization, not held-out generalization.

ALE uses the existing native Pi Podman revision protocol: a fresh workspace per
harness, three successive `solution.cpp` revisions, 50 public cases per round,
full official judging (`lite_version: false`, C++20/202301), and the exact
public-selected source for private judging. Codex receives the allowlisted public
round history only. Private aggregates remain outside search and version selection.
The native turn guard is 33 (32 tool opportunities plus final delivery); math
retains its 18-turn guard. Solver-wide timeouts are disabled, Bash is limited to
600 seconds, and the original judge limits remain separate.

On rootless Podman, bind `DOCKER_HOST` to a Docker-compatible API configured with
`userns = "keep-id"`. The official ALE Rust builder and C++ judge write through
host bind mounts as the caller's UID; a generic rootless API can map that UID to
a different host user. A working native Pi container alone does not verify this
separate judge binding. Check it with the original tools and one retained source.

The default Qwen profile binds a 131,072-token context, per-response remaining
context, medium reasoning, temperature 1/top-p 0.95/top-k 20, and compaction
reserve 16,384/recent 20,000. It requires the compatible serving `/tokenize`
contract. For `MODEL=gpt-6-luna`, provide `SOLVER_CONFIG_JSON` containing the
qualified model-specific Pi profile, including medium reasoning and the same
context/output rule; the generator does not infer Qwen sampling for another model.
`PI_IMAGE` must identify the prepared Pi 1.5.0 runtime. Credentials are read from
`OPENAI_API_KEY` and the independent `CODEX_BRIDGE_TOKEN` only during execution.

```bash
PI_IMAGE='sha256:<installed-pi-1.5.0-image-digest>' \
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
OPENAI_BASE_URL=https://solver.example/v1 CODEX_BRIDGE_CONFIG_JSON=/absolute/bridge.json \
SEED=0 OUTPUT=/absolute/fresh-output \
  bash examples/skydiscover_math_optimization/circle_packing/run_meta_harness.sh validate
```

`measurement.search_only: true` selects this public same-task path. Math also
sets `measurement.solution_rounds: 10`; independent `num_samples` remains 1.
Set `measurement.solution_start: best` to carry the best valid program across
harness measurements, or `original` to restart each harness from the upstream
program. Math launchers expose this through `SOLUTION_START=best|original`.
Both policies continue from the best valid program within each measurement.
ALE uses the explicit search envelope's `ale_feedback.rounds: 3`. `--resume`
reuses completed call journals and rejects unresolved effects; it does not
refill consumed slots. OpenCode/DeepSeek feedback adaptations remain separate
integrations, not implied by these Pi launchers.

## Engineering task inputs

The task directory fixes the benchmark and each method script fixes the method;
ambient `BENCHMARK` and `METHOD` variables do not change that selection. Both
tasks use the existing engineering Train/Validation/frozen-Test loop.

| Input | Contents |
| --- | --- |
| `SPLITS_JSON` | Disjoint canonical IDs under `train`, `validation`, `test`; 18/18/53 for Terminal-Bench or 32/32/236 for SWE-bench Lite |
| `BENCHMARK_CONFIG_JSON` | Dataset revision, assets and scorer settings shared by the three splits |
| `SOLVER_CONFIG_JSON` | Native agent inference, tool, turn and wall limits |
| `SYSTEM_PROMPT_FILE` | The native agent's initial system prompt |
| `SOLVER_BASE_URL`, `SOLVER_API_KEY` | Solver endpoint and execution credential |
| `SOLVER_MODEL`, `SOLVER_VERSION` | Selected solver model and prepared agent version |
| `OUTPUT` | Fresh output directory |
| `CODEX_BRIDGE_CONFIG_JSON`, `CODEX_BRIDGE_TOKEN` | Local Codex login bridge for optimization; Fixed needs no proposer |

```bash
SPLITS_JSON=/absolute/splits.json \
BENCHMARK_CONFIG_JSON=/absolute/benchmark.json \
SOLVER_CONFIG_JSON=/absolute/solver.json \
SYSTEM_PROMPT_FILE=/absolute/system-prompt.txt \
SOLVER_BASE_URL=https://solver.example/v1 OUTPUT=/absolute/fresh-output \
  bash examples/terminal-bench/run_fixed.sh validate
```

Use the corresponding method file in `examples/swe-bench/` for SWE-bench Lite.
Terminal-Bench uses batch size 9 and SWE-bench Lite uses 16; both use three epochs
and at most six new candidates, with the starting version measured separately.
`run_skillopt.sh` enables the four regular candidates plus two gated epoch-end
slow reviews, paired previous/current Train runs, and cross-epoch optimizer memory.
Keep exact split IDs and deployment files explicit. Execution requires the
selected Diana agent, task assets and verifier environment. The native
Harbor-free Terminus 2 and mini-SWE-agent v2 adapters remain prerequisites to
qualify; successful configuration validation does not establish native execution.

## Task assets and scoring

- **ALE-Bench:** prepare [upstream](https://github.com/SakanaAI/ALE-Bench) data and
  judge dependencies. `ALE_TASK` defaults to `ahc027`. The scorer evaluates submitted
  responses with public search seeds and a separate final audit.
- **SkyDiscover:** set `SKYDISCOVER_ROOT` to a clean
  [upstream](https://github.com/skydiscover-ai/skydiscover) checkout at
  `0d932b690670a7e544388ad362e9876c8bd256a0`. The catalog resolves each starting
  program and evaluator. AFlow also needs an admitted `AFLOW_ROOT` checkout.

```bash
SKYDISCOVER_ROOT=/absolute/clean/pinned/skydiscover \
PYTHON=/absolute/env/bin/python PI_BIN=/absolute/path/to/pi \
  bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate
```

`validate` may create directories, a plan and a Meta-Harness seed, without model
or evaluator dispatch. `--help` needs no deployment inputs.

## Budgets and results

Solver, reflection, method and outer limits are separate; retain the effective
plan. See [budget ownership](../reference/configuration.md). A completed response
still needs a valid official score. Final audit feedback must not enter search;
mathematics audits can share the search objective and do not prove held-out gains.

For reproducible comparisons, retain the exact recipe, environment and output.
Resume requires compatible run identities; see [recovery](history-and-recovery.md).

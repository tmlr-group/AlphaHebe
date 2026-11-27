# Pi harness optimization

The matched [ALE-Bench](ale/) and [SkyDiscover](skydiscover/) directories
contain each experiment's runtime, task rules, presets and protocol manifests.
Run these examples from a source checkout or the source distribution with
Hebe and the required providers installed. Keep existing output directories
with their recorded implementation when resuming.

## SkyDiscover three-task matrix

Use `sky_discover_matrix.py` to run any combination of
`circle_packing` (26 circles in a unit square), `third_autocorr_ineq` (C₃),
and `sums_diffs_finite_sets` (SkyDiscover's C₆) with GEPA, Meta-Harness,
AFlow, SkillOpt, or TextGrad. Each run uses a fresh standalone task and the
same unified Hebe → Diana → Pi and SkyDiscover container-evaluator route.
It uses SkyDiscover's original task definition, seed, and evaluator at
`700711ec4c37d0be677456f66d38461310c0bcf8`.

| Task | Metric to report | Search score |
| --- | --- | --- |
| `circle_packing` | Raw sum of radii ↑ | Valid sum of radii ↑ |
| `third_autocorr_ineq` | Raw C₃ ↓ | Reference / C₃ ↑ |
| `sums_diffs_finite_sets` | Raw C₆ ↑ | C₆ / reference ↑ |

SkillOpt receives a bounded, order-preserving reward for valid scores.
Diana evidence retains the unmodified judge score and raw metric. GEPA,
SkillOpt, and TextGrad search a prompt. Meta-Harness edits the allowed Pi
extension. AFlow searches a workflow that Pi runs through a trusted extension.
It can change draft guidance and add, remove, reorder, or condition up to two
review or revision steps. Each step can run unconditionally or depend on
whether the latest reply contains a fenced Python program. The initial
workflow has no added steps. Follow-ups use the same Pi session and its turn
budget. AFlow samples one parent from a pool of up to four scored workflows.

The final evaluation reruns the same task separately. All three evaluator
scripts ignore the train/test mode argument, so the result measures a fresh
sample on the same objective. Keep the judge evidence separate from the
optimization transcript.

### Setup and run

Install the approved Hebe/Core/Diana combination and Hebe's
`diana,evox-problems,gepa,aflow,skillopt,textgrad` extras. Use an existing
rootless Podman runtime and a pinned Pi image available on that host. Podman
builds the original evaluator directories with the locally available
`python:3.12-slim` image and each task's declared packages. Record the base
image ID and package resolution alongside comparison runs. The solver endpoint
must be reachable from the Pi container. Set `SKYDISCOVER_SOLVER_API_KEY` to a
solver-scoped credential and `OPENAI_API_KEY` to the host optimizer credential.

Prepare a clean SkyDiscover checkout at the commit above and a clean
[official AFlow checkout](../../../docs/guides/native-aflow-smoke.md) as
`SKYDISCOVER` and `AFLOW_ROOT`. For Meta-Harness, copy
`pi_extension_baseline/candidate.ts` into a new standalone Git repository and
commit it as the only tracked file. Set `PI_SOURCE` to that repository. The
existing Pi extension leaves the initial solver instruction intact.

From the repository root, with the approved environment active:

```bash
matrix=examples/text_opt_methods/harness_optimization/sky_discover_matrix.py
common=(
  --skydiscover "$SKYDISCOVER" --aflow-root "$AFLOW_ROOT"
  --source-workspace "$PI_SOURCE" --pi-image "$PI_IMAGE_ID"
  --model "$MODEL" --solver-api-base "$SOLVER_API_BASE"
  --optimizer-api-base "$OPTIMIZER_API_BASE"
)

# Resolve and load the pinned task assets for all 15 configurations.
python -I "$matrix" validate "${common[@]}" --output "$PLAN_DIR"
# Execute one cell, with one optimization iteration by default.
python -I "$matrix" run "${common[@]}" --task third_autocorr_ineq \
  --method skillopt --output "$RESULTS"
```

Use the same command with each of the three task IDs and the method IDs
`gepa`, `meta_harness`, `aflow`, `skillopt`, and `textgrad` to cover the full
matrix. Each cell writes its frozen plan, `experiment.json`, and native
history under `$RESULTS/<task>/<method>`. Use a separate validation output.
`--resume` applies to the previously recorded GEPA, Meta-Harness, and AFlow
cells with the identical command, output, and effective plan. Start a fresh
AFlow run when migrating from a prompt-only plan. Use a fresh run for TextGrad
and SkillOpt. The CLI defaults bound the engineering run and are not a matched
research comparison budget.


### Output retries for the matched runner (#151)

`sky_discover_matched.py run` and `supervise` read these optional settings from the top level of the JSON file passed to `--config`.

| Setting | Default | Behavior when enabled |
| --- | --- | --- |
| `retry_solver_output` | `false` | Repeat the current solve until the official evaluator accepts a program. An empty or invalid submission gets another attempt with the latest failure feedback and the same incumbent program. This also applies to Fixed Pi. |
| `retry_proposer_output` | `false` | Repeat the current outer round until it yields a new, admissible harness. A valid harness is evaluated once, even if it scores below the incumbent. This applies to all five methods. |
| `max_output_retries` | `10` | Number of additional attempts allowed per solve or proposal round with retries enabled. Set a nonnegative integer. |

A missing flag or an explicit `false` keeps the single-attempt policy for
that stage. With both flags enabled the plan still has a baseline and five
outer rounds, each with three logical solves. Fixed Pi still has 18 logical
solves. Each Pi solver attempt retains the 16-tool cap. The default allows
11 total attempts per solve or proposal round. If all attempts are rejected,
the cell stops and the runner reports the stage and attempt count in
`output-retry-exhausted.json`. The supervisor keeps this cell failed and
continues supervising the other cells. Infrastructure and evidence errors
still surface through the runner's existing recovery path.

The summary reports `solves_used` and `solver_attempts` separately. With
solver retries enabled, each `solve-NN/attempt-NNNN` has its own evidence,
and the top-level `solve-NN/verdict.json` identifies the accepted attempt
through `attempts_used`. On resume, the solver reuses a saved generation and
reclaims only the Pi container associated with an interrupted attempt without
a saved generation. Proposal attempts are kept in the method journal
or under the method's per-attempt directories. Resume with the same config
and output directory. Select a fresh output directory when enabling either
flag so the original comparison keeps its original policy and evidence.

### Apollo + Pi setting for the matched runner

An optional top-level `apollo_pi` object selects Apollo's tools with the
same Pi 1.5.0 agent loop, SkyDiscover task assets and official evaluator.
Set `python` to the isolated Apollo MCP provider interpreter and
`package_sha256` to the measured `alphaapollo` package hash from the
reviewed wheel built at Apollo commit
`09c6397d8ed2ef98b79f437f904c767f729f0c3f`. Use the Pi image whose
runtime bridge matches the approved Diana package.

The public tool surface consists of Apollo's `read`, `write`, `edit`,
`bash`, `grep`, `find`, `ls`, and `python_execute`. The isolated Pi
container and the host MCP session enforce the same 16-call budget per
attempt. Meta-Harness and AFlow still load the candidate extension in Pi.
The six methods are the five optimizers and `fixed_apollo_pi`. Use distinct
configuration files and output directories for each seed and solver setting.

`supervise --max-active N` limits the concurrent cells within one seed.
`status` reads the methods recorded by the supervisor for that seed's output.

## Matched ALE-Bench Lite comparison (#142)

Use [`ale_matched.json`](ale/ale_matched.json) for the matched GEPA and Meta-Harness
comparison in [#142](https://example.invalid/private-reference).
The historical SkyDiscover recipes below use a different protocol and are not
interchangeable with this one.

| Setting | Both methods |
| --- | --- |
| Tasks | `ahc008`, `ahc011`, `ahc015`, `ahc016`, `ahc024`, `ahc025`, `ahc026`, `ahc027`, `ahc039`, `ahc046`; one fresh run for each task and method. `lite_version: false` selects the full official case splits for these ten IDs. |
| Solver | Same initial Pi 1.5.0 harness and guidance, Qwen3.8-27B FP8, `medium`, `temperature=1`, `top_p=0.95`, `top_k=20`, seed 0, context 131,072. Native compaction reserves 16,384 and retains 20,000 recent tokens. Each inner round allows 128 agent turns and 600 s per Bash call, with no solver-wide deadline or fixed generation cap. |
| Physical budget | One baseline plus at most two distinct candidates per task. Each measured harness gets five Pi solves: one initial solution and four revisions with the latest workspace source and preceding public feedback. Repeated GEPA lookups reuse the completed measurement rather than rerunning Pi. GEPA’s task/verify limits govern logical callbacks, not fresh solves. |
| Judge | When an inner round has a workspace `solution.cpp`, Diana judges it (C++20, toolchain `202301`) on all 50 public cases, seeds 0–49. Missing submissions stay unscored. The judge uses eight workers and reuses containers. Select the best eligible public result; earlier inner rounds win ties. |
| Private audit | Diana judges the exact selected source once per eligible harness. Private evidence is for reporting, not selection, reflection, proposal, revision, or promotion. Keep native Diana outputs and each measurement's `private-audit.json` restricted; share `summary.json` separately. |

GEPA uses stateless JSON reflection with one optional truncation retry. It uses
the shared model, effort, context, seed, temperature and top-p, with explicit
`request_timeout_s: null` and search `wall_time_s: null`. The current stateless
reflection transport does not send `top_k`; the solver does. Meta-Harness uses
the locked Pi 1.5.0 proposer, public-history read tools, native compaction and a
20-model-call proposer cap. The proposer and solver budgets are separate.

Before running either arm, provide the pinned AlphaDiana install, official
[ALE-Bench judge revision](https://github.com/SakanaAI/ALE-Bench/tree/f7d927906dc1dcd860ee086e4560d576438b1354)
(1.6.1), official judge images and native Pi 1.5.0 image by immutable digest.
Point `ALE_BENCH_DATA` at the
[official dataset snapshot](https://huggingface.co/datasets/SakanaAI/ALE-Bench/tree/0f426173b4e4e73b09b2b3631ae0490f66b75f99)
with the catalog, task archives, and ranking data; verify the local files and
use `HF_HUB_OFFLINE=1` to avoid pulling a newer snapshot. Supply `OPENAI_API_KEY`
for the host optimizer and a separate `ALE_SOLVER_API_KEY` scoped to the solver
gateway. Native Pi loads proposed extension code in the solver container; the
solver credential must be safe to expose to that sandbox and must not be the
host optimizer credential. Do not put either key in the recipe.

Use an endpoint actually reachable from the solver container. Before a formal
run, use a bounded mock with the exact native Pi image to check that extensions
can affect the solver request, that the submitted file is read, and that both
roles send the intended sampling settings. Confirm 128K context and `/tokenize`
on the bound gateway. Record the image digests, dataset snapshot, initial
prompt digest, model identity and software revisions for both arms. The recipe
does not itself establish that a host meets these prerequisites.

From the repository root, use an unused output directory outside the checkout.
The GEPA reflection and Meta-Harness proposer URLs are resolved on the host;
the solver URL is resolved by the native runtime. Supply Pi's explicit SDK path
and its matching npm `package-lock.json` for the Meta-Harness proposer.
An unscored baseline can be edited but cannot win. No official score is
invented; if no harness qualifies, the public winner is `null`. An existing
output directory is never reused. The matched runner does not yet automatically
mock-check every proposed extension for a request-level effect; complete that
acceptance work before citing an official #142 comparison.

```bash
recipe=examples/text_opt_methods/harness_optimization/ale/ale_matched.json
python -m examples.text_opt_methods.harness_optimization.ale.matched "$recipe" \
  --task ahc008 --method gepa --output "$RESULTS/ahc008-gepa" \
  --solver-image "$PI_HARNESS_IMAGE" --solver-api-base "$PI_SOLVER_URL" \
  --reflection-base-url "$QWEN_GATEWAY_URL"

python -m examples.text_opt_methods.harness_optimization.ale.matched "$recipe" \
  --task ahc008 --method meta_harness --output "$RESULTS/ahc008-meta-harness" \
  --solver-image "$PI_HARNESS_IMAGE" --solver-api-base "$PI_SOLVER_URL" \
  --proposer-base-url "$QWEN_GATEWAY_URL" --sdk-path "$PI_SDK_PATH" \
  --sdk-lock-path "$PI_SDK_LOCK_PATH"
```

### Recover an interrupted baseline

Keep the original output intact. If Diana recorded a failed baseline with a
contiguous prefix of completed public rounds, run the same command into a
**new output directory**, adding `--resume-baseline-from OLD_OUTPUT` and
`--resume-baseline-receipt-sha256 SHA256`. The digest is from the original
`OLD_OUTPUT/measurement-00/diana/<run_id>.jsonl` receipt. The configuration,
official task and source digests must match; a new relay address or rebuilt
solver image is recorded explicitly in the lineage. Check the original image
and judge/data bindings before using a rebuilt image for a formal comparison.

Diana seeds a fresh Pi session from the last completed round's `solution.cpp`
(if there was a submission) and public feedback, then starts at the next round.
It does not re-solve or re-judge the imported rounds, replay an interrupted Pi
session, or restore unrelated workspace files. The original partial attempt is
still part of the run's cost. The new summary reports reused versus newly run
rounds separately. A completed baseline/private audit or already-started outer
search cannot be recovered with this flag.

### Recover an interrupted first GEPA candidate

When the baseline finished and the first candidate stopped before completing
any solver round, use the same GEPA command with a **new output directory** and:

```bash
  --resume-gepa-from "$OLD_OUTPUT" \
  --resume-gepa-baseline-sha256 "$ORIGINAL_DIANA_JSONL_SHA256" \
  --resume-gepa-proposal-sha256 "$ORIGINAL_PROMPT_UTF8_SHA256"
```

The baseline hash is from `measurement-00/diana/<run_id>.jsonl`. Hash the exact
UTF-8 bytes of `system_prompt` in `measurement-01/harness.json`, without adding a
newline, for the proposal hash. Keep the original GEPA logs beside the previous
run so the recorded first proposal can be verified. Use the same recipe, data,
solver image, verified provider and GEPA backend. This mode is separate from
`--resume-baseline-from`.

The baseline receipt is served from verified public evidence; its old private
audit is copied only for reporting. GEPA reuses the first proposal as a logical
reflection without a provider call or reconstructed raw response. The first live
work measures that candidate using the normal five solver rounds. GEPA makes at
most one new reflection for round two and still selects by public evidence.
This does not resume an in-flight solver or overwrite the failed run.

If a linked recovery attempt already completed some public solver rounds for
that same first candidate, also provide `--resume-gepa-candidate-from` (that
attempt's output directory) and `--resume-gepa-candidate-receipt-sha256` (its
`measurement-01/diana/<run_id>.jsonl` SHA-256). The original GEPA archive is
still required. The saved prefix and its workspace sources must match the
same proposal and benchmark. Diana starts a fresh session at the first
unfinished solver round, without solving or judging the imported rounds.
Do not point the new output at either archive.

## Historical SkyDiscover recipes

This example contains Pi optimization configurations for SkyDiscover ALE-Bench and selected SkyDiscover scientific problems:

- `ale/pi_ale_gepa.yaml`: GEPA changes the Pi `system_prompt` slot.
- `ale/pi_ale_meta_harness.yaml`: Meta-Harness changes the allowlisted Pi extension source at `pi_extension_baseline/candidate.ts`.
- `ale/pi_gepa_ale/<problem_id>.yaml`: one GEPA configuration per ALE-Bench problem.
- `ale/pi_meta_ale/<problem_id>.yaml`: one Meta-Harness configuration per ALE-Bench problem.
- [`ale/pi_ale_revisions.yaml`](ale/pi_ale_revisions.yaml): the full-split #142 revision route through the baseline CLI.
- `skydiscover/pi_gepa_sky_discover/<problem_id>.yaml`: one GEPA configuration per selected SkyDiscover problem.
- `skydiscover/pi_meta_sky_discover/<problem_id>.yaml`: one Meta-Harness configuration per selected SkyDiscover problem.

The ALE files copy each problem's official SkyDiscover `prompt.system_message` verbatim. The current SkyDiscover set is `ahc008`, `ahc011`, `ahc015`, `ahc016`, `ahc024`, `ahc025`, `ahc026`, `ahc027`, `ahc039`, and `ahc046`. The current scientific set contains `circle_packing` and `third_autocorr_ineq`; promotion must be reported as cross-task transfer because the validated evaluators do not provide an independent train/test split.

Both arms use **Qwen/Qwen3.8-27B** for the target and proposer, the same SkyDiscover ALE prompt, the same rootless-Podman-backed Pi runtime, and the same ALE evaluator. The outer objective is the experiment setting:

```text
Optimize the harness to improve scores.
```

The YAML files embed the corresponding SkyDiscover task prompt. They are templates and require the runtime environment below before execution.

## Model alignment for issues #38 and #39

All 26 execution templates and both protocol manifests now name Qwen3.8-27B.
The 20 per-problem ALE templates and ALE manifest previously still named
Qwen3.6-35B-A3B; the other templates already named Qwen3.8. This update changes
model selection and gives every execution template a model-explicit
`pi-qwen3-8-27b-...` run ID. Prompts, baseline `candidate.ts`, task inventories,
seeds, repeat counts, timeouts, token limits, evaluator settings and method
budgets are unchanged.

Use a fresh run/output directory and retain previous results at their original
identities. Do not resume a Qwen3.6 run with this configuration or combine its
results with Qwen3.8 as one unchanged comparison. Repeats also need distinct
run IDs and output directories. `--model` overrides the target only, not the
proposer: changing that flag alone does not align both roles. The endpoint must
actually serve the declared checkpoint; its model name is not proof of weight
identity. Record the resolved checkpoint/tokenizer revision and runtime/image
identities in the experiment's provenance.

This is **not** a reproduction preset for the patched AHC008 deployment in
[issue #38](https://example.invalid/private-reference).
Its explicit thinking-effort/budget interface is proposed in
[Diana #125](https://example.invalid/private-reference), not in this
package's current pinned runtime. No dependency pin or local image is changed
here. Do not infer that `medium`, a separate 32,768-token thinking budget, six-hour
attempts or MTP acceleration are enabled by these templates. Freeze and validate
the effective thinking policy separately before formal comparisons, using the
same policy for baseline and candidates. No experiment was launched by this update.

## Preparation

From this directory, the operator must provide a rootless Podman runtime, the Pi image, and a model endpoint:

```bash
export PI_HARNESS_IMAGE=<pi-harness-image>
export OPENAI_BASE_URL=<qwen-openai-compatible-endpoint>
export OPENAI_API_KEY=<api-key>
```

Install the repository dependencies and the ALE-Bench extras required by the evaluator according to the repository benchmark instructions.

Meta-Harness needs a clean nested Git baseline for the candidate workspace. Initialize it once:

```bash
cd pi_extension_baseline
git init
git add candidate.ts
git -c user.name=Hebe \
    -c user.email=hebe@example.invalid \
    commit -m "Baseline Pi extension"
cd ..
```

Do not edit `candidate.ts` for the baseline preparation. The optimizer creates candidate revisions during the run.

## Run GEPA

```bash
python ../../../scripts/run_baseline.py \
  --harness pi \
  --model Qwen/Qwen3.8-27B \
  --algorithm gepa \
  --benchmark ale_bench \
  --config ale/pi_ale_gepa.yaml \
  --output runs/qwen3-8-27b_pi_ale_gepa
```

GEPA searches the prompt slot. It does not modify `candidate.ts` in the current AlphaHebe adapter.

## Run Meta-Harness

```bash
python ../../../scripts/run_baseline.py \
  --harness pi \
  --model Qwen/Qwen3.8-27B \
  --algorithm meta_harness \
  --benchmark ale_bench \
  --config ale/pi_ale_meta_harness.yaml \
  --output runs/qwen3-8-27b_pi_ale_meta_harness
```

Meta-Harness searches the `candidate.ts` source workspace while the target model still receives the same ALE system prompt.

The configurations request 20 optimization iterations. The ALE examples retain an outer trial cap of 21; the SkyDiscover GEPA and Meta Harness examples use 40. A trial counts evaluations, so this cap does not guarantee 20 completed iterations. Record actual completed iterations and the stopping reason. Complete preparation and preflight checks before claiming a result.

## Frozen protocol manifests

The manifests are documentation-only protocol records. `run_baseline.py` does not consume their seed, repeat, or scheduling fields; an external experiment runner must turn those records into separate runs.

The experiment-level protocol is separate from the per-problem execution YAMLs:

- [`ale_protocol.yaml`](ale/manifests/ale_protocol.yaml) records all ten ALE problems, three public search seeds (`1, 2, 3`) per problem, three search repeats, and independent private promotion repeats.
- [`sky_discover_protocol.yaml`](skydiscover/manifests/sky_discover_protocol.yaml) records disjoint `circle_packing` search and `third_autocorr_ineq` promotion and three repeats per side. The official evaluators expose no valid seed `1/2/3` interface. The manifest identifies the promotion claim as cross-task transfer.


## Per-problem commands

From this directory, replace `<problem>` with one of `ahc008`, `ahc011`, `ahc015`, `ahc016`, `ahc024`, `ahc025`, `ahc026`, `ahc027`, `ahc039`, or `ahc046`:

```bash
# GEPA
python ../../../scripts/run_baseline.py \
  --harness pi --model Qwen/Qwen3.8-27B \
  --algorithm gepa --benchmark ale_bench \
  --config "ale/pi_gepa_ale/<problem>.yaml" \
  --output "runs/qwen3-8-27b_pi_gepa_ale_<problem>"

# Meta-Harness
python ../../../scripts/run_baseline.py \
  --harness pi --model Qwen/Qwen3.8-27B \
  --algorithm meta_harness --benchmark ale_bench \
  --config "ale/pi_meta_ale/<problem>.yaml" \
  --output "runs/qwen3-8-27b_pi_meta_ale_<problem>"
```

The SkyDiscover configurations use the same command shape with `--benchmark evox_problems` and the files under `skydiscover/pi_gepa_sky_discover/` or `skydiscover/pi_meta_sky_discover/`.


## SkyDiscover checkout

The SkyDiscover YAMLs intentionally use this portable placeholder:

```yaml
repository_path: /absolute/path/to/skydiscover
```

Before running, replace it with the actual local checkout path and pin the required revision:

```bash
git clone https://github.com/skydiscover-ai/skydiscover.git "$SKYDISCOVER"
git -C "$SKYDISCOVER" checkout 700711ec4c37d0be677456f66d38461310c0bcf8
```

## Parallel execution note

The current AlphaHebe entrypoint executes one configuration run at a time. These YAML files do not implement a parallel scheduler or a worker pool. Operators who want to run independent problem/repeat runs concurrently may write an external bounded orchestration script and choose its concurrency from the available Podman, vLLM, CPU, memory, and evaluator capacity. Search iterations inside one run remain sequential.

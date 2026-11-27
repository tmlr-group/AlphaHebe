# ALE-Bench optimization protocols

## Matched ALE-Bench Lite comparison (#142)

Use [`ale_matched.json`](ale_matched.json) for the matched GEPA and Meta-Harness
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
recipe=examples/ale_bench/ale_matched.json
python -m examples.ale_bench.matched "$recipe" \
  --task ahc008 --method gepa --output "$RESULTS/ahc008-gepa" \
  --solver-image "$PI_HARNESS_IMAGE" --solver-api-base "$PI_SOLVER_URL" \
  --reflection-base-url "$QWEN_GATEWAY_URL"

python -m examples.ale_bench.matched "$recipe" \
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


The legacy `pi_*` YAML recipes retain their original settings. Copy [seed_harness/candidate.ts](seed_harness/candidate.ts) into a new standalone Git workspace before editing it. Their protocol remains distinct from the matched #142 recipe above. [SkyDiscover protocols](../skydiscover_math_optimization/PROTOCOLS.md) describe the separate cross-task math comparison.

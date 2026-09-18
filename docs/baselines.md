# Unified baseline experiments

`scripts/run_baseline.py` runs one frozen improvement experiment arm end to end
through the pinned AlphaDiana runtime: baseline evaluation, harness/prompt
optimization, or model training, followed by an independent final evaluation
and a persisted report.

```bash
python scripts/run_baseline.py \
  --harness pi \
  --model Qwen/Qwen3.6-35B-A3B \
  --algorithm grpo \
  --benchmark ale_bench \
  --config configs/baselines/pi_qwen_grpo_ale.yaml \
  --output runs/pi_qwen_grpo_ale
```

The four CLI identity selections (`--harness`, `--model`, `--algorithm`,
`--benchmark`) override the same fields in the YAML configuration; every other
experimental decision lives in the configuration file. Structural keys are
validated strictly: unknown or misspelled keys in any section, `harness.config`
overrides of the frozen `image`/`model`/`api_base`/`api_key` inputs,
declarations of both the literal and the environment-variable form of one input
(for example `image` together with `image_env`), unknown optimizer
connection-override and budget keys, and null optimizer connection-override
values are rejected at load time before anything executes. The GEPA engine options are validated by
the optimizer itself at run start. The fully resolved specification and its digest are
frozen at load time; together with the arm result they are persisted to
`experiment.json` in the output directory when the arm completes.

## Supported matrix

| Choice | Values |
|---|---|
| Harness | `pi`, `deepseek_harness` (rootless Podman, immutable image) |
| Model | any OpenAI-compatible endpoint model (harness arms); local full safetensors checkpoint (SFT/GRPO arms) |
| Algorithm | `none`, `sft`, `grpo`, `gepa`, `meta_harness` |
| Benchmark | `ale_bench`, `hle_verified`, `evox_problems` |

All five arms start independently from the same frozen baseline model and
harness:

| Arm | Model | Harness | What changes |
|---|---|---|---|
| `none` | original checkpoint | original | nothing; final evaluation only |
| `sft` | updated weights | fixed baseline | weights from selected trajectories |
| `grpo` | updated weights | fixed baseline | weights from on-policy group updates |
| `gepa` | original weights | optimized | system prompt |
| `meta_harness` | original weights | optimized | allowlisted extension source file |

## Split protocol per benchmark

Search feedback and final evaluation are separated by the benchmark's own
protocol, enforced before any execution:

- **ALE-Bench**: search/promotion load the same frozen problem set; search uses
  public-seed evaluation, promotion uses private-seed evaluation (the official
  evaluator judges both; only seed visibility differs). SFT/GRPO additionally
  require disjoint train and held-out problem inventories.
- **EvoX problems**: search uses `train`-mode evaluators, promotion uses
  `test`-mode evaluators from the same pinned SkyDiscover checkout. The
  promotion's independence rests entirely on the selected evaluators actually
  distinguishing those modes, and at the pinned revision no validated problem
  does: the SkyDiscover Python backend documents `mode` as ignored (covering
  `circle_packing`), and `third_autocorr_ineq`'s `evaluate.sh` ignores the
  argument (Diana #92's validation record) — so promotion currently replays
  the search evaluation and is not held-out evidence. Treat every EvoX
  promotion score as confirmatory only until an independent split protocol
  is approved.
- **HLE-Verified**: protected final audit; only `--algorithm none` may evaluate
  it. Optimization and training arms are rejected explicitly.

## Environment and credentials

Credentials are referenced by environment variable name only; values never
appear in commands, configuration files or persisted reports.

| Variable | Used for |
|---|---|
| `PI_HARNESS_IMAGE`, `DEEPSEEK_HARNESS_IMAGE` | immutable `sha256:<64 hex>` harness image IDs |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | target model endpoint |
| `HF_TOKEN` | gated HLE-Verified dataset access |

Prerequisites per benchmark and harness follow `docs/benchmarks.md` and
`docs/native-harness.md`: rootless Podman with the built native image, Docker
plus the `ale-bench` extra for ALE judging, and a pinned SkyDiscover checkout
for EvoX. The model endpoint itself must accept tool calls: start vLLM with
`--enable-auto-tool-choice` and a matching `--tool-call-parser` (Pi and the
DeepSeek harness send tools with `tool_choice: auto`; a plain chat endpoint
fails every request with HTTP 400).

SFT/GRPO additionally need the isolated trainer environment (Python with
torch, verl and the pinned AlphaApollo checkout), one idle GPU selected with
`training.gpu` (exported to the trainer job as `CUDA_VISIBLE_DEVICES`), and
`training.python` pointing at that environment's interpreter. See
`docs/model_learning.md`.

## Outputs

Every arm writes into its output directory:

- `experiment.json` — resolved specification, digest and arm result.
- `summary.json` — arm-level scores, decisions and artifact locations.
- `history/` — the durable run repository (versions, executions, promotions).
- `private/` — run-private material (mode 0o700, access token guarded); for
  the `none` arm this also holds execution-private evidence.
- Arm-specific outputs: `selected/` (harness/config artifacts) or, for SFT/GRPO,
  `exported-model/` (the gate-selected checkpoint manifest) plus
  `private-evaluation/` (promotion evidence) and `jobs/` (isolated trainer job
  directories). When the promotion gate retains the incumbent or rejects the
  final candidate, the unselected candidate is still preserved under
  `exported-candidate/`, clearly named so it can never be mistaken for the
  deliverable.

GEPA/Meta-Harness arms accept `--resume` to recover interrupted optimization
from the durable call journals; resuming requires the original output's run
history, private access token, baseline record and call journals, the same
`run_id` and an unchanged configuration — otherwise rerun into a fresh output
directory. Evaluation and training arms reject `--resume`:
their reruns must be explicit linked replays (`python -m
alphahebe.integrations.diana.replay` / `DianaModelEvaluator.replay`), never
silent re-execution.

The entrypoint and the `configs/baselines/` examples live in the repository
checkout; they are not part of the installed wheel. Run `scripts/run_baseline.py`
from a checkout with the pinned AlphaDiana submodule present.

## Current limitations

- SFT/GRPO sampling does not run through Pi containers: SFT samples through the
  configured checkpoint-v1 harness (`hebe_local_model`, or SFT-only
  `hebe_opencode`), and GRPO samples through the trainer's native single-turn
  token client (`training.harness` names the promotion-evaluation harness for
  both algorithms). Training-capable Pi sampling — native token IDs, assistant
  masks and behavior logprobs captured through the Pi serving path, plus GRPO
  group collection and weight publication — is pending the agreed AlphaDiana
  delivery; when it lands, the arm binds it by changing `training.harness`
  without CLI changes.
- Training sampling is text-only and single-turn: ALE problems with statement
  images cannot be sampled for training; prefer text-only problems.
- The DeepSeek harness sends `reasoning_effort: high`; endpoints that reject
  that field fail every request.
- Qwen training runs full-weight (safetensors) checkpoints; adapter training
  is not wired into the entrypoint.

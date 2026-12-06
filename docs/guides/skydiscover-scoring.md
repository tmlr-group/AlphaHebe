# SkyDiscover scoring prerequisites

The shell launchers under `examples/skydiscover_math_optimization` retain the
original `evox_problems` experiment. Pi's `runtime=process` describes the agent;
it does not select the scoring backend. Diana resolves the actual evaluator
from the clean SkyDiscover revision
`0d932b690670a7e544388ad362e9876c8bd256a0`. If the task ships
`evaluator/Dockerfile` and `evaluator/evaluate.sh`, that route uses **Podman**, even
when a Python verifier is also present.

Both `validate` and `run` print the selected evaluator and check the Podman
executable and service before preparing the model. On macOS, install Podman,
initialize its machine once, start it, and check `podman info`. A successful
preflight for the fixed-solution launcher retains its receipt in memory until
the workflow owns its output directory. `run_naive.sh run` exclusively creates a
new directory, then writes `scorer-preflight.json` before starting the solver. An
existing directory (including an empty or receipt-only directory) is rejected
without changing its files. `validate` writes the receipt with its plan.
Preflight does not build an image or run an evaluator. Image dependencies and
candidate execution still need the original container-qualified environment.
Validation alone does not qualify
a complete optimization experiment.

The shared CLI also keeps preflight results in memory for legacy recipes and
unified GEPA runs. A legacy evaluation or training arm writes its receipt only
after exclusively creating its output directory. A fresh unified run writes it
after the resolved-plan owner accepts the directory. Legacy optimizers retain
their own output/admission logic and publish the receipt on successful return.
Resume requests update a receipt only after the resumed run succeeds, including
the inner owner's journal and identity checks. A refused resume with no original
`resolved-plan.json` leaves the entire output tree unchanged. The backend probe
itself still runs before any model work, even when recovery will be refused;
its current result is printed to stderr without overwriting saved evidence.

```bash
PYTHON=/absolute/venv/bin/python \
SKYDISCOVER_ROOT=/absolute/clean/skydiscover \
WORK_ROOT=/absolute/private/work \
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh validate
```

The launcher regression profile runs the official `run_naive.sh` through its
real CLI and fixed-solution lifecycle, using an info-only Podman shim and
constructed Pi/scorer boundaries. It checks zero model requests when Podman is
missing, a fresh run that reaches the solver with its receipt already present,
and unchanged existing outputs. It also exercises a legacy
`alphahebe.baseline-experiment.v1` recipe through the actual CLI and the official
GEPA shell's refused-resume path. The legacy run uses a constructed Diana
execution boundary while retaining its real evaluation arm and history. This
profile is not real Podman qualification:

```bash
python -m pytest -q tests/integration/diana/optimization/test_solution_launcher.py
```

## Separate native Circle Packing configuration

The separate native configuration uses Diana's `evox_native` benchmark and scorer,
with task ID `circle_packing_square`, the same pinned seed and original Python
verifier. Prepare its catalog through the installed Core CLI:

```bash
python -I -m alphacore_cli.evaluation.evox_catalog \
  --repository /absolute/clean/skydiscover \
  --revision 0d932b690670a7e544388ad362e9876c8bd256a0 \
  --task circle_packing_square --output /absolute/new/native-catalog.json
```

Install Hebe's `diana,evox-native` extras and the approved matching Core CLI.
Configure `EvoXNativeBenchmark.load_tasks` with this catalog and an explicit
`authority` (`search` or `promotion`); configure `EvoXNativeScorer.setup` with
`{"native": {"python": "/absolute/venv/bin/python"}}`. The verifier executes in
the supported native sandbox (Seatbelt on macOS). Pass only the benchmark's
`public_task` to the model; retain the complete source, its SHA-256, model
response, runtime identity and both score receipts. Check the shipped seed and
an overlapping-circle negative control through the same scorer.

Native qualification is specific to the selected provider combination and
**Circle Packing square**; qualify the exact current artifacts before execution. It is a separate configuration, not an automatic fallback for the
three shell recipes, third autocorrelation, finite sets, arbitrary SkyDiscover
tasks, or a completed Pi/GEPA optimization. Search and promotion receipts for
the same mathematical verifier demonstrate reproducible candidate validity;
they are not independent evidence of optimizer improvement.

## Native Circle Packing GEPA launcher

The [native launcher](../../examples/skydiscover_math_optimization/circle_packing/run_native_gepa.sh)
is an explicit `native_code` + `evox_native` recipe using the shared GEPA runner,
Diana runtime approval, original verifier, selection and durable recovery.
It does not select Pi or Podman. Install `cli,diana,gepa,evox-native`, prepare
the pinned catalog above, and select an authorized local model endpoint:

```bash
export PYTHON=/absolute/venv/bin/python
export NATIVE_CATALOG=/absolute/new/native-catalog.json
export MODEL=your-local-model
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY=local
OUTPUT=/absolute/new/native-validation \
  bash examples/skydiscover_math_optimization/circle_packing/run_native_gepa.sh validate
export OUTPUT=/absolute/new/native-gepa
bash examples/skydiscover_math_optimization/circle_packing/run_native_gepa.sh run
```

The default native interpreter is `PYTHON`; set `NATIVE_PYTHON` explicitly to
select another approved runtime. Preflight checks both authorities and the
native sandbox before creating run output or calling the model. The default
budget is two iterations, 12 trials, 24 search solver calls and 24 search
measure calls, 8 reflection calls, 8192 solver tokens and 2048 reflection
tokens. Model-specific options use the shared `--set` interface. The launcher
never extracts code fences or repairs generated source before scoring.

Resume with the same environment, output and configuration:

```bash
bash examples/skydiscover_math_optimization/circle_packing/run_native_gepa.sh run --resume
```

The shared journal reuses completed work; changed identities and unresolved
external effects remain errors. Inspect `experiment.json`, the durable history
and retained source/score receipts. This recipe qualifies an executable native
Circle Packing optimization path. Search and promotion use separate execution
authorities over the same mathematical task, not held-out quality evidence or
a guarantee that GEPA improves the baseline.

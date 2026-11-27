> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Run SkyDiscover tasks through Hebe and Diana

Diana owns candidate execution and scoring. Hebe supplies the harness and can
run a baseline or an existing harness optimizer against those measurements.
Bind a clean SkyDiscover checkout at
`700711ec4c37d0be677456f66d38461310c0bcf8` for the single-file route. The
native ARC catalog has its own explicit upstream revision.

## Static task recipes

List the available selectors and choose one for each run. The selector
replaces the recipe's benchmark while keeping its model, harness and budgets.

```sh
python scripts/run_baseline.py list-skydiscover --skydiscover-root "$SKYDISCOVER"
python scripts/run_baseline.py validate --config my-hebe-recipe.yaml \
  --skydiscover-root "$SKYDISCOVER" --skydiscover-task math/circle_packing \
  --output "$RUN_ROOT/preflight"
python scripts/run_baseline.py run --config my-hebe-recipe.yaml \
  --skydiscover-root "$SKYDISCOVER" --skydiscover-task math/circle_packing \
  --output "$RUN_ROOT/circle-packing"
```

Use a recipe with configured model and harness endpoints. Install the task's
scientific dependencies. Containerized evaluators use Podman and require the
original evaluator's local base image and build dependencies. The task list
is an asset inventory. It includes 17 concrete math variants, five ADRS
tasks, QNN, HotPotQA, four GPU Mode tasks and Sky Festival.

The old C₃ template wording has been corrected. Raw C₃ is minimized and the
official normalized reward is maximized. Circle Packing and C₃ evaluators
ignore train/test mode, so same-objective repetitions report repeatability.
SkyDiscover's C₆ task uses a separate mathematical objective from the SimpleTES
Sum–Difference benchmark.

## Tasks with additional evaluator setup

| Task | Required binding |
| --- | --- |
| ALE-Bench | Use the [official-judge recipe](https://example.invalid/private-reference). That recipe has the ten upstream task IDs. |
| Frontier-CS | Use benchmark and scorer `frontier_cs`. Bind `repository_path`, `revision`, `frontier_repository_path`, `frontier_revision`, numeric `problem_ids`, and scorer `judge_url`. Frontier-CS v1.0.0 provides the 172-problem inventory. The official judge is an independently prepared service. |
| ARC-AGI-2 | Create the catalog with `python -m alphadiana.benchmarks.evox.arc_catalog`. Pass the generated `catalog.json` and an official task ID to [the native loop](https://example.invalid/private-reference). The final audit re-runs the selected harness and scores its generated source. |
| GPU Mode | Set `measurement.benchmark.scorer_config.gpu_mode` to `{image: "sha256:<local image ID>", device: "GPU-<UUID>"}`. Use one concurrent evaluator and see the image contract in Diana's SkyDiscover task documentation. |
| KernelBench | Use `evox_problems` with one task entry `{id: kernelbench_l1_p1, path: benchmarks/kernelbench, kernelbench: {level: 1, problem_id: 1}}`. Set the same explicit GPU image and device scorer fields. Stage the official Hugging Face reference cache for the resolver and image. |
| HotPotQA | Set `measurement.benchmark.scorer_config.hotpot_qa` to `{index_root: "/absolute/BM25/assets", hf_home: "/absolute/HF/cache"}` and provide `SKYDISCOVER_SCORER_API_KEY`. The original DSPy evaluator uses the same evaluation set for both modes. The evaluator performs many model calls per measurement, so set the outer budget accordingly. |
| Sky Festival | Set `measurement.benchmark.scorer_config.sky_festival` to `{}` for the GPT-5 generator and judge defaults. Provide `SKYDISCOVER_SCORER_API_KEY`. The harness outputs an image-generation prompt, then Diana generates one image and scores it with the pinned rubric. The report stores the image digest and category scores. |
| Harbor | Use benchmark and scorer `sky_harbor`. Bind a task directory digest, local image ID and single file destination for every task. See Diana's Harbor task documentation for compatible tasks and verifier limits. |

Frontier-CS and Harbor can run as baseline recipes via `measurement.benchmark`.
For harness optimization use explicit `measurement.search` and
`measurement.promotion` Diana envelopes. Give Frontier-CS disjoint problem IDs
over the same source checkouts. Give Harbor disjoint IDs and task directory
digests. Report those results as transfer to different tasks. All required
images, model endpoints, credentials and data are supplied by the caller.

For package and source setup use the candidate Diana revision bound by Hebe's
provider pin and the [verified installation procedure](../development/package-provenance.md).

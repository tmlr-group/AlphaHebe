# Start a text optimization experiment

Install the selected [CLI/provider profile](installation.md). The [experiment index](../../examples/README.md) groups current examples by task; each task keeps its launch scripts, inputs and method recipes together.

```sh
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh --help
```

Supply the required `--skydiscover`, `--pi-image`, `--model`, `--solver-api-base`, `--optimizer-api-base` and a fresh `--output` when starting that task. Select the installed interpreter with `PYTHON=/absolute/environment/bin/python`. Meta-Harness additionally needs a clean `--source-workspace`, and AFlow needs the approved `--aflow-root`.

Use the [task README](../../examples/skydiscover_math_optimization/circle_packing/README.md) and [protocol](../../examples/skydiscover_math_optimization/PROTOCOLS.md) before live execution. Model credentials, images and endpoints remain caller-selected; help only parses arguments. Keep original run environments for recovery.

The earlier generic numeric/workflow walkthrough has been retired from the user example distribution. Its [frozen guide](https://example.invalid/private-reference) belongs to that source revision; test-owned fixtures are not user entrypoints.

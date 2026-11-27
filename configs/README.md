# Configuration index

Runtime defaults and packaged schemas live beside their owners in `alphahebe/`.
This directory contains explicit check profiles and example experiment inputs.

| Directory | Purpose |
| --- | --- |
| [acceptance/](acceptance/README.md) | Named verification profiles, prerequisites, and interpreter requirements |
| [baseline/](baseline/) | Method templates and unified-experiment examples for configuring a run |
| [baselines/](baselines/) | Frozen comparison-arm recipes, including ALE, EvoX, and HLE workload choices |

`baseline/` and `baselines/` serve different purposes. Method templates show how
to configure an algorithm; comparison recipes preserve the settings of a named
experiment arm. Keep recorded model, task, budget, and workspace choices in their
original recipes rather than treating the two directories as interchangeable.

`baselines/pi_extension_baseline/` is the workspace seed for those comparison
recipes. The seed under `examples/text_opt_methods/harness_optimization/` belongs
to the harness examples. Each becomes its own mutable Git workspace when used,
so neither location is a shared runtime implementation.

Task-specific demonstrations and their supporting configurations belong in
[examples/](../examples/README.md). Acceptance profiles describe existing checks;
they do not authorize launching a model, training run, or live workload.

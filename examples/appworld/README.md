# AppWorld GEPA / ComBEE extraction

Moved from [Apollo #456](https://example.invalid/private-reference).
GEPA and ComBEE already live in `alphahebe/methods/gepa/`; this change does not
introduce a duplicate optimizer. Apollo retains the Environment and public
dataset preparation, not the optimization driver.

## Available now

- `gepa_combee_protocol.py`: four-seed AB/BA ordering, 20 proposals,
  40-task reflection minibatches, 20/140 reflection-call caps, split and plan
  checksums. It reads the prepared manifest's version, not a guessed constant.
- `analyze_results.py`: JSON/CSV/Markdown reports and paired bootstrap analysis.
- `alphahebe/integrations/appworld.py`: strict official-success projection,
  bounded search-only feedback, and task/scenario completion aggregation.
- `docs/migrations/appworld/`: original code and tests, with source commit
  attribution, preserved as **non-executable** migration records.

```bash
python -m examples.appworld.gepa_combee_protocol \
  --data-dir /absolute/prepared-data --root /absolute/new-plan
python -m examples.appworld.analyze_results /absolute/new-plan/run-sequence.tsv \
  --output /absolute/new-plan/report
```

The analyzer consumes existing official result files; it does not execute agents.
An incomplete report is not an experiment pass.

## Remaining integration gate

The pinned AlphaDiana revision has no AppWorld harness. Generated files are
**plans, not runnable optimization configurations** and explicitly record
`requires_diana_appworld_adapter`. The old runner called Apollo's optimization
entry point and is intentionally not an executable compatibility wrapper here.
This PR remains draft until execution can use a verified Diana AppWorld adapter.

That adapter must preserve stateful episodes, native official scoring, independent
train/dev/test_normal workspaces, dataset and implementation identity, and cleanup.
Wire it through Hebe's existing `ConfigurationArtifactAdapter`, `DianaExecutor`,
GEPA optimizer and `RunRepository`, not through Apollo `RunConfig`. Promotion
records and `test_normal` feedback must never reach reflection. Require real
sampling and held-out checks before claiming an improvement experiment works.
Model endpoints and transport are caller-owned; the historical Luna/Terra
subscription settings remain documentation, not hardcoded runtime defaults.

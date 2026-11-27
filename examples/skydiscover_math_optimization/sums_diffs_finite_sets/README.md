# sums_diffs_finite_sets text optimization

Run from a source checkout or unpacked source distribution with the selected Hebe, Core and pinned Diana wheels installed.

Each `run_<method>.sh` selects this task and one of GEPA, Meta-Harness, TextGrad, SkillOpt or AFlow. Supply `--skydiscover`, `--pi-image`, `--model`, `--solver-api-base`, `--optimizer-api-base` and a fresh `--output`. Meta-Harness additionally requires `--source-workspace`; AFlow requires `--aflow-root`. Use `PYTHON=/absolute/environment/bin/python` to select the installed environment.

```bash
bash examples/skydiscover_math_optimization/sums_diffs_finite_sets/run_gepa.sh --help
```

[Provider prerequisites, budgets and recovery](../PROTOCOLS.md) remain part of the protocol. Existing run receipts retain their original source identity. New paths do not authorize old in-flight runs to resume under changed code.

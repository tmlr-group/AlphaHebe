# SkyDiscover math optimization

Choose one mathematical problem, then its method launcher:

| Subproblem | Objective | Entry points |
| --- | --- | --- |
| [circle_packing](circle_packing/) | Maximize the sum of radii for 26 circles in a unit square | `run_<method>.sh`; `run_native.py` retains the existing native Pi route |
| [third_autocorr_ineq](third_autocorr_ineq/) | Minimize C3 | `run_<method>.sh` |
| [sums_diffs_finite_sets](sums_diffs_finite_sets/) | Maximize the C6 lower bound | `run_<method>.sh` |

The method names are `gepa`, `meta_harness`, `textgrad`, `skillopt` and `aflow`.

```bash
bash examples/skydiscover_math_optimization/circle_packing/run_gepa.sh --help
```

Provide the selected installed interpreter through `PYTHON=/absolute/environment/bin/python`, then the explicit model endpoints, Pi image, pinned SkyDiscover checkout and fresh output directory. Meta-Harness needs a clean source workspace (start with `seed_harness/candidate.ts`); AFlow needs its approved upstream checkout. See [protocols](PROTOCOLS.md) for exact flags, budgets, provider pins and recovery requirements.

The root Python modules implement the common three-problem runner, the matched #151 runner, output retries, optional Apollo tools and the baseline CLI's source catalog. They belong to this experiment family; there is no separate shared example package. Existing score rules, task populations and budgets are unchanged. Historical runs must retain their original implementation identity/environment.

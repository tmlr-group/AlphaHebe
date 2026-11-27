# Validation scope

This reference separates interface validation from the recorded exploratory results
below. Public package qualification remains a separate requirement.

| Check | What it can establish | What it cannot establish |
| --- | --- | --- |
| Documentation links, syntax and selected file trees | Navigation, available source targets and publication exclusions | A working model endpoint or valid scientific result |
| Config compilation / launcher help | Field ownership, task/method binding and preflight behavior | Completed target execution or expected quality |
| Unit/contract tests | The covered algorithm, boundary, failure and recovery cases | All optional engines or platforms |
| Installed wheel/sdist checks | Exact artifact contents, resource presence, RECORD/source agreement and selected imports | Unexecuted GPU/native paths |
| Native sampling | Actual token capture, repeat behavior and policy/logprob checks for that profile | Changed weights or improved quality |
| Training/reload | Actual updates, finite metrics and reload of selected/rejected checkpoints | Held-out gains without an independent evaluation |
| Scientific comparison | Defined tasks/seeds/budgets, valid scores and the stated comparator | Generality beyond the evaluated population |

## Qualify an environment

Validate the exact package combination on each selected platform. Record the
source/artifact identities, interpreter, builder, executed checks and unavailable
profiles. Documentation and packaging checks do not qualify model access, native
containers, GPU training or scientific results. See [compatibility](compatibility.md).

## Reporting results

Report artifact versions, platform/dependencies, tasks/splits, agent/method,
settings, seeds, budgets, completed counts and validity rules. Distinguish
infrastructure failures, incomplete work and valid low scores; state uncertainty.

Keep raw logs, machine/checkpoint paths, model outputs and receipts privately.
Publish a separate scoped summary; never edit evidence while retaining its old hash.

## Recorded exploratory results

### Scope and protocol

This section summarizes the mathematical-task first-pass closeout recorded on
2026-11-25 at 01:21 HKT. All 18 task/method cells finished. Each cell has one
experiment RNG seed, **0**, and one selected source rejudged independently by the
original verifier. The report records reproduction of every selected raw score.

| Field | Recorded condition |
| --- | --- |
| Model / solver | `qwen3.8-27b-fp8` through pinned Pi 1.5.0 |
| Tasks | `circle_packing` (26 circles), `third_autocorr_ineq` (C₃), `sums_diffs_finite_sets` (C₆) |
| Task assets | [SkyDiscover at `700711e`](https://github.com/skydiscover-ai/skydiscover/tree/700711ec4c37d0be677456f66d38461310c0bcf8), with original verifiers and a common prepared starting program per task |
| Fixed Pi | At most 18 consecutive program-evolution rounds with a fixed harness |
| Hebe methods | Initial harness plus at most five proposal rounds; three consecutive solves per measured harness, at most 18 solver slots per task/method |
| Per-solve controls | At most 16 tool invocations and 18 assistant turns, with no solver-wide wall-clock deadline; the original verifier's limits remain in force |
| Accounting | Rejected, duplicate or empty proposals consume an outer round; optimizer calls and tokens are additional and recorded separately |

The recorded GEPA recipe used `standard` reflection. SkillOpt used `patch` mode,
one epoch and at most five localized updates, with slow update and meta-skill disabled.

The table reports the **best valid raw objective** for the selected source,
rounded to six decimal places as recorded in the closeout. Arrows identify the
objective direction; bold values are best within this single recorded seed.

| Method | Circle packing ↑ | Autocorrelation C₃ ↓ | Finite sets C₆ ↑ |
| --- | ---: | ---: | ---: |
| Fixed Pi | 2.564211 | 1.523580 | 1.109543 |
| GEPA | 2.606147 | **1.469177** | 1.109949 |
| Meta-Harness | **2.609324** | 1.483052 | 1.111099 |
| TextGrad | 2.513901 | 1.496707 | 1.117309 |
| SkillOpt | 2.566488 | 1.480271 | **1.122326** |
| AFlow | 2.580040 | 1.478936 | 1.109801 |

This is an exploratory, same-task comparison with one run per cell. Repeated-seed
uncertainty and held-out generalization are unmeasured. Current shell launchers
contain standalone recipes, with their own defaults; this table describes the
earlier matched protocol. ALE-Bench is outside this report's task coverage.

### Completion and recorded costs

| Solver-slot outcome | Count |
| --- | ---: |
| Valid score | 184 |
| Invalid result | 63 |
| No submission | 16 |
| Interrupted before a complete generation was saved | 34 |
| **Total solver slots** | **297** |

The closeout records token and tool receipts for all 263 complete generations.
The shared solver-slot ceiling does not imply equal token or total optimizer
cost. Values below are recorded usage, with outer costs shown separately.

| Task | Method | Best slot | Solver tokens | Outer rounds / dispatches | Outer tokens | Judge receipts / final rejudge |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Circle Packing | Fixed Pi | 18 | 4,943,274 | 0 / 0 | 0 | 16 / 1 |
| Circle Packing | GEPA | 15 | 6,886,932 | 5 / 5 | 79,899 | 16 / 1 |
| Circle Packing | Meta-Harness | 12 | 5,311,272 | 5 / 25 | 466,626 | 13 / 1 |
| Circle Packing | TextGrad | 12 | 5,448,079 | 5 / 35 | 354,046 | 17 / 1 |
| Circle Packing | SkillOpt | 12 | 7,625,275 | 5 / 14 | 377,459 | 17 / 1 |
| Circle Packing | AFlow | 3 | 6,605,120 | 5 / 5 | 19,660 | 10 / 1 |
| C₃ | Fixed Pi | 12 | 6,669,987 | 0 / 0 | 0 | 14 / 1 |
| C₃ | GEPA | 17 | 3,987,592 | 5 / 5 | 69,142 | 17 / 1 |
| C₃ | Meta-Harness | 14 | 5,962,360 | 5 / 62 | 2,536,505 | 15 / 1 |
| C₃ | TextGrad | 8 | 6,382,501 | 5 / 35 | 338,988 | 15 / 1 |
| C₃ | SkillOpt | 4 | 3,764,400 | 5 / 18 | 224,862 | 14 / 1 |
| C₃ | AFlow | 3 | 4,446,887 | 5 / 5 | 16,416 | 14 / 1 |
| C₆ | Fixed Pi | 9 | 11,683,330 | 0 / 0 | 0 | 11 / 1 |
| C₆ | GEPA | 12 | 9,436,571 | 5 / 4 | 230,402 | 9 / 1 |
| C₆ | Meta-Harness | 15 | 6,128,085 | 5 / 39 | 1,018,875 | 13 / 1 |
| C₆ | TextGrad | 1 | 9,613,057 | 5 / 35 | 153,372 | 15 / 1 |
| C₆ | SkillOpt | 6 | 10,464,015 | 5 / 6 | 227,673 | 17 / 1 |
| C₆ | AFlow | 5 | 3,187,059 | 5 / 5 | 15,385 | 4 / 1 |

Two outer records have incomplete usage; interrupted generations have unknown
token use. A superseded Circle Packing × SkillOpt transport-failure attempt is
retained separately from the 297-slot ledger: three solver slots and five outer
calls preceded the authorized same-seed replacement. The other 17 cells retained
their existing checkpoints. C₆ Fixed Pi's final slot was interrupted; its selected
source came from slot 9 and was successfully rejudged.

This is a scoped aggregate summary. Original receipts, model outputs, source
programs, source/environment identities and operational records remain privately
retained. The summary does not qualify the current release's installed-provider
or scientific validation profiles.

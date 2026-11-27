# Optimization components

| Package | Responsibility |
| --- | --- |
| [control/](control/) | Evaluation effects, budgets and protected promotion. |
| [search/](search/README.md) | Candidate selection, scoring and revision policies. |
| [optimizer/](optimizer/README.md) | Agent decisions, mutation and session recovery. |
| [evidence/](evidence/) | Typed observations, diagnosis and repair evidence. |
| [methods/text/](methods/text/) | TextGrad, GEPA, SkillOpt, Meta-Harness and AFlow. |
| [methods/model/](methods/model/) | SFT, DPO, GRPO, CoDaPO, OPD, RewardFlow and Self-HPO semantics. |
| [skills/](skills/) | Packaged runtime instructions and their resource identities. |

Package entry points are inert. Optional providers remain selected at integration boundaries.

# Optimization components

| Package | Responsibility |
| --- | --- |
| [lifecycle/](lifecycle/README.md) | Shared improvement stages, controlled effects, budgets, candidate evaluation, selection and continuation. |
| [methods/agent/](methods/agent/README.md) | Skill-guided Agent decisions and bounded session orchestration for harness or model improvement. |
| [evidence/](evidence/) | Typed observations, diagnosis and repair evidence. |
| [methods/text/](methods/text/) | TextGrad, GEPA, SkillOpt, Meta-Harness and AFlow. |
| [methods/model/](methods/model/) | SFT, DPO, GRPO, CoDaPO, OPD, RewardFlow and Self-HPO semantics. |
| [skills/](skills/) | Packaged runtime instructions and their resource identities. |

Package entry points are inert. Optional providers remain selected at integration boundaries.

The [RSI lifecycle index](lifecycle/README.md) maps initialization, feedback,
proposal, evaluation, selection/promotion and retained experience onto their
existing owners. Algorithms stay in methods; history stays in `alphahebe.runs`.

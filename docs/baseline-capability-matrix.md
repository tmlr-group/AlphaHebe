# Baseline capability matrix

The machine-readable source is [`baseline-capability-matrix.yaml`](baseline-capability-matrix.yaml).
Every row is classified as `supported`, `experimental`, `unsupported`, or `blocked`.

| Method | Artifact | Native owner | Current status |
| --- | --- | --- | --- |
| `none` | control arm | `alphahebe.control` | supported |
| `agent_driven` | authorized agent recipe | `alphahebe.improver` | supported |
| `gepa` | prompt/configuration | `alphahebe.methods.gepa` | supported |
| `meta_harness` | pinned source file | `alphahebe.methods.meta_harness` | supported |
| `textgrad` | prompt | `alphahebe.methods.textgrad` | experimental |
| `skillopt` | prompt | `alphahebe.methods.skillopt` | experimental |
| `aflow` | workflow | `alphahebe.methods.aflow` | experimental |
| `sft` / `grpo` | checkpoint | Apollo trainer | supported |
| `dpo` | checkpoint + preference data | offline DPO backend | blocked until backend/data/cache are prepared |

The target harness, endpoint, model identity and artifact scope remain separate
from the Hebe optimizer agent. TextGrad and SkillOpt require a real target
harness bridge that supplies task sampling and scoring; the runner does not
substitute a plain LLM question-answering loop.

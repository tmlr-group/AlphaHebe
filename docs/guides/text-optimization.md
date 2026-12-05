# Text, skill, workflow and source optimization

Choose the mutable artifact, then its method. The [unified runner](baselines.md)
uses each method's native implementation; evaluation and independent promotion
remain separate from proposals.

| Method | Mutable material | Configuration and limits |
| --- | --- | --- |
| GEPA | Prompt | `method: gepa`, `artifact.kind: prompt`; engine options under `optimizer.engine`; reflection under `internal_models.reflection` |
| ComBEE | GEPA reflection strategy | Opt in through `optimizer.engine.reflection_strategy: combee`; retains the same evaluator and promotion boundary |
| TextGrad | Prompt | `method: textgrad`; selected official dependency and actual target feedback; current bridge requires one search problem/one sample and no resume |
| SkillOpt | Prompt/skill text through the prompt adapter | `method: skillopt`; Math/ALE retain the single-problem bridge, while engineering uses the multi-epoch reference loop with slow reviews and optimizer memory |
| Meta-Harness | Declared source entrypoint | `method: meta_harness`, `artifact.kind: source`, `artifact.source.workspace` and `entrypoint`; explicit proposer and objective |
| AFlow | Admitted workflow configuration | `method: aflow`, `artifact.kind: workflow`; approved upstream root, digest and `optimizer.mutable_paths`; no arbitrary topology editing |

## GEPA and ComBEE

GEPA binds task sampling, reflection and evaluation to artifact/trial adapters,
subject to call, trial and time budgets. Add this **option fragment** to a valid
GEPA recipe to select ComBEE:

```yaml
optimizer:
  engine:
    reflection_strategy: combee
    combee:
      duplication_factor: 2
      batch_reflection: true
      require_concurrent_transport: true
```

ComBEE duplicates/shards feedback for Map/Reduce reflection. Concurrency requires
transport support; adaptive batch control is separately configured. Logical calls
and physical requests are counted separately. See [engine parameters](../reference/methods.md).

## Source and workflow changes

Meta-Harness needs a clean independent workspace and declared editable entrypoint,
with judge inputs kept outside. The optional `structured_chat` proposer still
requires artifact validation and measured scores.

AFlow needs its upstream implementation and digest. Mutable paths exclude
evaluators, budgets and task populations. Retain upstream source and search
records for supported continuation.

## Agent-guided choices

Use [agent optimization](agent-driven-optimization.md) for skill-guided decisions.
Native methods, strategy features and agent sessions are distinct routes.
Lifecycle tools enforce budgets, artifact validation and evaluation in the agent route.

See [edit policy](text-edit-policy.md), [launchers](benchmarks.md) and
[recovery](history-and-recovery.md).

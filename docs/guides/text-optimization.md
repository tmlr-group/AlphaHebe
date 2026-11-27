# Optimize text, skills, workflows and source

Choose the mutable artifact first, then the method. A method proposes changes;
the evaluator measures them. Selection and independent promotion are recorded
separately. The [unified runner](baselines.md) preserves each method's native
implementation and does not silently replace it with an agent session.

| Method | Mutable material | Configuration and limits |
| --- | --- | --- |
| GEPA | Prompt | `method: gepa`, `artifact.kind: prompt`; engine options under `optimizer.engine`; reflection under `internal_models.reflection` |
| ComBEE | GEPA reflection strategy | Opt in through `optimizer.engine.reflection_strategy: combee`; retains the same evaluator and promotion boundary |
| TextGrad | Prompt | `method: textgrad`; selected official dependency and actual target feedback; current bridge requires one search problem/one sample and no resume |
| SkillOpt | Prompt/skill text through the prompt adapter | `method: skillopt`; official dependency and method options; current native bridge has the same single-problem/no-resume constraints |
| Meta-Harness | Declared source entrypoint | `method: meta_harness`, `artifact.kind: source`, `artifact.source.workspace` and `entrypoint`; explicit proposer and objective |
| AFlow | Admitted workflow configuration | `method: aflow`, `artifact.kind: workflow`; approved upstream root, digest and `optimizer.mutable_paths`; no arbitrary topology editing |

## GEPA and ComBEE

GEPA's engine lives in `alphahebe.optimization.methods.text.gepa`. It binds task
sampling, reflection and evaluation to the selected artifact/trial adapters.
Requested steps are bounded by trial, call and time budgets. The returned final
artifact must be supported by recorded measurements.

The following is an **option fragment**, to add to an otherwise valid GEPA recipe:

```yaml
optimizer:
  engine:
    reflection_strategy: combee
    combee:
      duplication_factor: 2
      batch_reflection: true
      require_concurrent_transport: true
```

ComBEE duplicates/shards feedback and uses Map/Reduce reflection. Transport
concurrency, logical call accounting and actual provider requests remain separate.
Adaptive batch control needs its own recorded timing and state. Do not infer
parallel execution or efficiency gains from selecting this option. Use the
engine's validator for supported keys and compatible transport capabilities.

## Source and workflow changes

Meta-Harness receives a clean independent source workspace. Declare the editable
entrypoint and keep judge inputs outside it. A syntactically valid replacement or
successful local compile is not a benchmark score. `structured_chat` is an
explicit proposer option where supported; it does not waive artifact validation.

AFlow requires its upstream implementation and content identity. Its mutable
paths are an allowlist, not permission to change evaluators, budgets or task
populations. Keep upstream source and completed search records for supported
continuation.

## Agent-guided choices

To have an agent select admitted actions and strategies, use the separate
[agent optimization](agent-driven-optimization.md) route. Runtime skills guide
decisions; lifecycle tools still own budgets, source validation and evaluation.
Do not equate native GEPA, a GEPA-inspired strategy feature set and a skill-driven
agent merely because their reflection prompts are similar.

See [method APIs](../reference/methods.md), [edit policy](text-edit-policy.md),
[benchmark launchers](benchmarks.md) and [recovery](history-and-recovery.md).

# Executable method steps: issue 80

This is an incremental implementation record for
[issue #80](https://example.invalid/private-reference), based on
`47e27e7`. It does not establish the five-method or single-problem effect gates.
Native and skill-bound modes are recorded separately.

## Available steps

| Recipe | Executable steps | Scope and limits |
| --- | --- | --- |
| TextGrad native | `TextGradSteps.forward`, `update`, `admit` | One shared text prompt. Forward retains real question/response dependencies; update performs the official aggregate/backward/TGD sequence. Internal validation keeps ties and rolls back regressions. No graph serialization or resume. |
| TextGrad with dependency feedback | Same steps, plus the packaged `dependency-feedback` skill at the reflection boundary | Explicit `optimizer_config.strategy_skill: dependency-feedback`; native mode remains the default. The loaded instructions reach backward/update model calls, and their SHA-256 is returned in `extras.skills`. This is a distinct recipe, not native stochastic parity. |
| Meta-Harness native | `SourceArchive.request`, `rebuild`, `observe` | Only measured sources become parents. The existing adapter owns the replacement allowlist; the existing controller executes and owns receipts. The existing journal owns proposal recovery. |
| GEPA native | Existing upstream search and reflection adapter | Complete extraction of coverage/task/admission/merge steps remains pending. |
| SkillOpt native | Existing official trainer and metered model bridge | Complete analyst/merge/rewrite/gate step extraction remains pending. This entry is not a completed decomposition. |
| AFlow native | Existing official search, graph/trial/experience adapters | Complete independently callable tree/experience recipe extraction remains pending. Configuration scope and existing resume checks remain authoritative. |

The public exports live beside their native methods. There is no second budget,
permission database, evaluator or promotion mechanism. Both native recipes now
consume their extracted steps directly; they do not invoke another whole-method
loop as an operator.

## State, evidence and failures

A `ForwardBatch` retains ordered losses and counts attempted and invalid target
executions separately. Only its creating `TextGradSteps` session can consume it,
once, while its prompt still matches. Exactly one admission must complete after
each update before another forward step; edits between update and admission are
rejected. An exception with unknown effects poisons
the session; retries must be reconciled by the caller. Invalid executions do not
create a feedback loss. Existing native scoring-error penalties are unchanged;
this refactor does not qualify them as measured task-zero evidence.

`PromptAdmission` is an internal search decision, not independent promotion.
Validation scores must be finite and non-boolean. The graph session consumes the
same metered task and reflection ports as the original loop, so step boundaries
do not reset call/time budgets. Native minibatch RNG, graph aggregation and
backward-engine cleanup retain the original owners.

`SourceArchive` validates the artifact receipt, aggregate score and every per-task
score before mutating its frontier. Execution receipt IDs must be nonempty and unique; they
remain distinct from source labels because the controller adds its trial prefix
and owns exact execution binding. Malformed late task scores previously could
partially change a frontier; admission is now atomic. Returned proposal history
and retained feedback do not alias mutable caller data. Rejected and incomplete
proposals are recorded by the outer recipe and never become eligible parents.

## Example: explicit TextGrad skill binding

Pass this through the existing text optimizer's `optimizer_config` argument:

```yaml
strategy_skill: dependency-feedback
```

Only that skill is compatible with this recipe; unknown bindings reject before
target/model execution. The skill is loaded with `importlib.resources` from the
installed package, not developer skills or ambient filesystem discovery. Default
native output records `textgrad-native-steps.v1`; the optional mode records
`textgrad-skill-steps.v1`. Every completed step records attempted/invalid/loss
counts, its actual candidate validation score and the internal admission result.
The baseline experiment compiler and real Diana target bridge belong to #81.

## Qualification boundaries

Contract tests cover existing native behavior, actual TextGrad graph propagation,
foreign/stale/duplicate graph rejection, unknown-effect retry rejection, invalid
execution exclusion, ties/rollback, preflight binding rejection, loaded skill
hashes and source admission atomicity. Scripted task/reflection seams establish
engineering behavior only. They cannot establish an improvement on ALE.

Still required for #80: complete remaining method extractions, phase-scoped
catalog/recipe bindings for all five methods, a compatible recombination, actual
changed-artifact target loops on Pi/DeepSeek/OpenCode, public-seed search followed
by precommitted private-seed evaluation, repeated whole optimizations and frozen
confirmation of at least two mechanisms. Keep the issue open until those gates
are supported by evidence. Linux and NVIDIA testing are excluded from this Mac
validation request; scientific results are not inferred from that exclusion.

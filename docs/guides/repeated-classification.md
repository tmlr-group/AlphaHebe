# Repeated classification search

`integrations.bindings.classification_search.RepeatedClassificationTrials` executes each
requested task occurrence `repeats` times, without reusing model outcomes. Each
callback receives only candidate source and a deep copy of the public input;
private labels and human guidance join the feedback after execution.

The classification pipeline's default `classification-compact.v2` projection
accepts generic JSON evidence under `executions[].evidence.observation`.
Structured `result` and `calls` fields remain available when supplied; absent
fields are not replaced with fabricated results or traces. `summary.results`
appears only when every repeat supplies a result, including an explicit null.
Service-call inputs are omitted by default and can be retained explicitly with
`retain_call_inputs=True`; other transport schemas need a caller-owned projection.

The callback must return a valid class prediction and actual execution evidence,
enforce the supplied timeout, and persist request/result records under its unique
execution ID. Exceptions and malformed results abort the measurement; partial
successes are not silently averaged. There is no automatic retry of unknown
completion. Source runners must provide their own isolation.

For full-population selection, each example's agreement is weighted by
`N / (number_of_classes * class_count)`, so the average score is Balanced Accuracy.
Reflection minibatches use these same population weights, not a newly balanced
batch objective. The report also includes unweighted Accuracy, class recall and
prediction counts. A subset missing classes has `balanced_accuracy: null` rather
than claiming full-class coverage. Repeats are averaged, not majority-voted or
selected by their best result.

Only `train` batches expose examples and human guidance. Selection returns
numeric scores and evidence IDs. Build the optimizer's runner with **training
examples only**; its selection population is also drawn from training. Load a
separate validation evaluator after the selected candidate has been frozen and
recorded. Validation is not an allowed optimization batch. Never return its
per-case feedback to the optimizer.

`GEPASearchConfig.max_iterations` optionally caps started search iterations,
including merges, and defaults to unlimited. It applies across GEPA/Meta-Harness
switches in auto mode. On exhaustion the next begin call returns
`budget_exhausted` before model execution. Evaluator-call budgets remain separate.

These APIs are building blocks, not a complete deployed experiment launcher.
Readiness additionally requires validated split identities, complete frozen
public inputs, unchanged model/provider conditions, candidate-effect smoke tests,
durable final artifact/report output and verified held-out data isolation.

## Reuse identical frozen final evaluations

Training `run()` and `measure()` remain independent executions. After freezing a
candidate, use `measure_frozen(..., cache=cache)` for final evaluation only:

```python
from alphahebe.runs.frozen_evaluation import FrozenEvaluationCache

cache = FrozenEvaluationCache(
    private_cache_dir,
    runtime_identity={"model": model_config, "execution_code": execution_commit},
    evaluator_identity={"scorer_code": scorer_commit},
)
result = final_evaluator.measure_frozen(
    frozen_candidate, final_task_ids, cache=cache,
    execution_id="final-baseline", timeout_s=1800,
)
measurement = result["result"]["measurement"]
```

Identity includes the complete artifact, supplied runtime/evaluator identities,
ordered cases, inputs, labels, human guidance, classes/weights, repeat count,
workers and timeout. Callers must pin all result-affecting execution/scoring
configuration; model name alone is insufficient. Any changed identity gets a
different record. Reuse records `reused=True` and the original `execution_id`;
reports must not count shared results as additional independent model calls.

Only explicitly complete results are reusable. Pending/failed records are
preserved and refuse automatic retries; changed/corrupt results fail loudly.
Unix controllers sharing a per-key lock cannot dispatch duplicate evaluations.
Keep the cache directory private and inaccessible to optimization models.

To measure variability deliberately, pass `independent=True` and a fresh
execution ID. This creates a separate evaluation and never reuses a result.
The cache is not wired into training feedback or GEPA admission.

# Repeated classification search

`integrations.classification_search.RepeatedClassificationTrials` executes each
requested task occurrence `repeats` times, without reusing model outcomes. Each
callback receives only candidate source and a deep copy of the public input;
private labels and human guidance join the feedback after execution.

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

# Issue #423 AppWorld GEPA/ComBEE Results

This report is populated by `examples.appworld.analyze_results` after completed formal arms.

Report each seed's official AppWorld TGC, SGC, and `(TGC + SGC) / 2`, followed by the four
raw paired `ComBEE - GEPA` differences and the preregistered 10,000-sample paired bootstrap
95% confidence interval. Classify the result as positive only when the lower bound is above
zero, negative only when the upper bound is below zero, and unresolved otherwise.

Also report wall time, model calls, input/cached-input/output tokens, and environment/model
failure rates. Establish model identity, transport and cost from original execution evidence;
do not infer them from the historical experiment defaults. Record missing measurements as
unavailable. State whether any quota pause resumed from a verified persisted boundary.

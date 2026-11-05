# Diagnosed components and actual changes

The caller can supply `AgentWorkflowOptimizer(component_map={...})`, mapping
generic component IDs to `files` and observed `services` lists. Files must be
inside the mutable artifact boundary; this map never grants extra permissions.
No component name or scoring rule is inferred by Hebe.
An observation-only component can declare an empty files list and nonempty
services. Diagnosing it does not permit editing its protected implementation;
an indirect repair still requires an explanation.

With a map, the model records targets using `record_diagnosis_targets` before
proposing. Hebe reports which of their files actually changed. An unchanged
target requires an explicit indirect-repair explanation. This is a structural
check, not a claim that changing the file fixes the problem. Revisions retain
the original targets; their rationale explains any indirect changes.

`read_change_comparison` reads one repair or paired preservation occurrence.
Repair comparisons retain the exact original diagnosis observations even when
later measurements overwrite the current parent feedback. They do not read
selection observations or held-out data. Duplicate task occurrences remain
ordered. Actual inputs, outputs and call indexes are grouped using the caller
service map; unrecognized steps are retained separately.

The classification feedback projection can explicitly enable
`retain_call_inputs=True`. It retains only supplied messages/request/input/payload
fields from authorized training executions. Existing projections keep the old
default of removing rendered request copies. Bind this opt-in in feedback identity:
it changes both information visibility and context cost. Actual final validation
remains a separate measurement and must never pass through model-facing feedback.

The protocol and component map participate in run identity. Start a fresh run;
do not resume a history produced without these capabilities.

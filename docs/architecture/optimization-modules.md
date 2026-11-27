# Diagnosis, mutation, acceptance and search

Optimization has four responsibilities. Search schedules the other three; it is
not a fourth sequential stage after acceptance. The RSI layout preserves public
SDK/application operations, YAML keys, tool names, scoring rules and persisted
records; internal module imports use canonical owners.

| Responsibility | Input and interface | Output and authority |
| --- | --- | --- |
| Diagnosis | Read authorized search evidence; record a finding, hypothesis, component targets and observable repair/preservation checks before proposal. | Evidence-bound diagnosis and frozen checks. It cannot expose protected promotion observations or grant mutation permission. |
| Mutation | Propose or revise an artifact against a diagnosed parent within caller-authorized files or training recipes. | New immutable candidate, digest, lineage and actual-change audit. It cannot invent a measurement or admit itself. |
| Acceptance | Execute a candidate through the bound measurement owner; assess frozen checks and paired extra observations. | Actual measurements, repair outcomes and preservation audit. Unknown, failed or noncomparable execution never means success. |
| Search | Choose parent/method/batch/component, reserve budget, decide continuation/admission, rank candidates and select a frozen result. | Next search action or selected candidate. It consumes acceptance evidence and keeps method policy distinct from measurement. |

The workflow implementations are explicit collaborators of the search state:
`lifecycle/proposal/diagnosis.py`, `lifecycle/proposal/mutation.py`,
`lifecycle/evaluation/workflow.py` and `lifecycle/selection/workflow.py`.
The ordered feature scheduler lives in `lifecycle/selection/batched.py`, using
batch specializations of those collaborators. `methods/agent/workflow.py` composes
the search with the optimizer session and durable recovery. The checkpoint
branch has distinct contracts under the lifecycle proposal/evaluation model collaborators; its search owner
is `lifecycle/selection/model.py`, and training effects remain in `lifecycle/model.py`.
These branches share existing evidence primitives, not an artificial common
training/file-mutation API.

Acceptance has two information boundaries. In-loop candidate checks and extra
training-task audits may return authorized feedback to diagnosis. Final
independent promotion runs after the optimizer exits through the existing
controller/acceptance binding. Protected data never enters diagnosis or repair.
Disabled promotion does not construct or load a validation dataset.

## Workflow interfaces

The composition root installs `state.diagnosis`, `state.mutation`, and
`state.acceptance`. Each collaborator receives the same controller-owned state;
it does not copy candidates, observations, counters or journals. Ordered search
installs the batch implementations before exposing tools. There are no dynamic
method proxies or duplicate compatibility implementations.

| Collaborator | Calls used by search/tool grants |
| --- | --- |
| `WorkflowDiagnosis` / `BatchDiagnosis` | `read_evidence(arguments)`, `record(arguments)`, `record_targets(arguments)`, `record_checks(arguments)`; read-only repair, preservation and actual-change comparisons. |
| `WorkflowMutation` / `BatchMutation` | `read_candidate(arguments)`, `propose(arguments)`, `revise(arguments, revision_binding)`; canonical adapter rebuild precedes edit/digest audit and storage. Search authorizes the parent/phase/budget and supplies the revision binding before calling mutation. |
| `WorkflowAcceptance` | `measure_candidate(arguments)` returns complete-envelope feedback; `assess_repair(candidate_id, evidence)` evaluates frozen output checks. |
| `BatchAcceptance` | `measure(candidate_id, split, ordered_ids, phase)` returns paired occurrence evidence; `audit_preservation(candidate_id, step)` measures extra training cases. |
| `WorkflowSearch` / `BatchToolState` | Guarded `tools()` expose the existing public tool schemas; search applies configured admission, revision decisions, full selection and `record()` serialization. |

The measurement collaborator reaches effects only through `state.runner.run`,
so journal replay still restores the original execution owner's receipts.
Output-check results and extra-task audits are separate from the search policy
that consumes them. Final promotion remains outside all optimizer tool grants.

Revision continuation and scoring belong to search. `repair-until-pass` rejects
unresolved checks on exhaustion; `feedback-only` records outcomes without
forcing repair; `sequential-repair` executes the configured chain and ranks its
measured versions. Its existing `repair_required` status can mean continuation
even after checks pass. Weighted composite ranking is not a hard no-regression
guarantee. This refactor retains these distinct semantics and record names.

Shared infrastructure keeps its existing owners: task adapters and YAML
composition in `workflows/fixed/` and `integrations/`, immutable artifacts in
`artifacts/`, execution and protected promotion in `optimization/lifecycle/`, durable receipts,
journals and locks in `runs/`, session recovery in `lifecycle/continuation.py`, and
provider-specific sessions in `integrations/pi/`. These services do not acquire
diagnosis, mutation or ranking policy.

Numeric tasks such as Circle Packing use numeric workflow observations or the
Diana source adapter, primary numeric quality, and optional independent
acceptance. Classification tasks such as the
Downstream consumers opt into repair checks, paired extra tasks and text-edit policy
through YAML. Neither task name selects a search branch. Real executors, data
and acceptance bindings remain caller-owned; deterministic YAML regressions
verify composition and controller behavior, not live task quality.

Feature configuration and composition constraints are specified in [strategy-features.md](../guides/strategy-features.md). Legacy method names are expanded only at the input boundary.

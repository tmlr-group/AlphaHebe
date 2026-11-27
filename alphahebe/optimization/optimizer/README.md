# Agent-controlled search and recovery

The optimizer model chooses authorized feature combinations and issues controlled
tools. Recovery preserves sampling, admission, merge, scoring and repair rules.

## Module ownership

- `diagnosis.py`: evidence-bound findings, component targets and pre-proposal
  output-check declarations; read-only authorized repair/preservation feedback.
- `mutation.py`: canonical candidate rebuilding, edit audits and revision lineage.
- `acceptance.py`: complete-envelope/ordered measurements, output checks and
  paired extra-task audits; final protected promotion remains controller-owned.
- `search.py`: candidate state, guarded tool grants, method/revision admission
  decisions and selection. `batched.py` specializes ordered sampling/merges/ranking.
- `_tool_schema.py`: shared numeric validation and JSON tool schema primitives.
- `contracts.py`: provider-neutral tools, sessions and optional checkpointed
  session capability. `OptimizerSessionInterrupted` means a runtime-confirmed
  transient interruption, not a bad candidate or an invalid configuration.
- `workflow.py`: composes harness skills, optimizer sessions, search and recovery.
- `model.py`: grants diagnosed SFT/GRPO tools to a bounded optimizer session.
- `control/model_search.py`: owns model-search budgets, training observations and
  repair acceptance; `control/model.py` owns training effects and final promotion.
  See [model pipeline](../../../docs/guides/diagnosed-model-optimization.md) for its
  explicit interruption limits; workflow recovery below does not apply to model search.
- `control/_model_search/`: diagnosis, mutation and acceptance collaborators for
  the checkpoint branch's distinct training contracts.
- `features.py`: immutable module strategies and composition constraints.
- `batched.py`: ordered batches, feature dispatch and lineage merge scheduling.
- `_policy_backend.py`: optional fixed coverage/epoch/merge implementations and provenance.
- `legacy.py` / `gepa.py`: one-time old-input expansion and legacy Python import surface.
- `recovery.py`: replays committed tool decisions and measurement receipts;
  joins controller progress to the runtime's saved conversation.
- `runs/optimizer_checkpoint.py`: atomic private operation/context storage.
- `control/resuming.py`: verifies canonical execution receipts against durable
  execution identity and authority before reuse.

See [interfaces and responsibilities](../../../docs/architecture/optimization-modules.md)
for the four modules and shared infrastructure. Python entry points, YAML keys,
tool schemas and durable record formats remain unchanged by this split.

## Select state within a bounded context

`read_state({})` returns the complete existing state. To read specific values,
pass explicit JSON paths, for example
`read_state({"paths": [["pending"], ["budget"], ["candidates", "candidate-0001", "status"]]})`.
The response is `{"values": [{"path": [...], "value": ...}, ...]}` in request order.
String path components select dictionary keys; nonnegative integer components
select array entries. Invalid paths are rejected, including booleans, negative
indices and attributes outside the authorized state. These reads still consume
the same tool-call budget and never execute measurements.

Projection is explicit: it preserves each selected value and leaves every other
state value accessible through subsequent queries. A selected subtree can still
be large; choose narrower paths when necessary. Candidate files and authorized
training evidence remain behind their existing dedicated tools. Resumed ordered
search segments first request pending work, budget, iteration and active strategy,
then read additional state or evidence as needed. Full method skills, revision
requirements, independent measurements and controller termination stay in effect.

## What survives interruption

With a `SearchJournal`, each controlled tool intent is recorded before dispatch
and its result after completion. Each measurement within a tool has a separate
receipt. Replaying these decisions reconstructs candidates, method switches,
diagnoses, outstanding repairs, policy RNG draws, sampler state and counters.
Segment-start progress and the sealed continue/finish decision are saved too;
restarting cannot turn a completed stop decision into an extra model session.
The trial runner's `restore_trial` restores budgets and lineage without calling
the executor. The built-in workflow controller implements this contract.
Custom trial runners must implement it before interrupted search can resume;
missing support fails rather than repeating successful evaluations.

`RepeatedClassificationTrials` implements this owner contract when callers
provide a private `receipt_directory` and explicit `execution_identity` covering
the executor and target runtime. Its owner receipt saves complete observations
and metrics separately from model feedback, including selection measurements.
Recovery checks the population, labels, guidance, candidate, parent, batch,
deadline, repeats and runtime, then recomputes scores without invoking the
executor. Only verified receipts restore counters and reporting; an incomplete
measurement remains unresolved. Receipt storage does not make training reuse
automatic: fresh training requests still execute, and duplicate dispatches fail.

A runtime with `run_durable` saves finalized messages and tool acknowledgements
through a synchronous checkpoint callback. The controller's delivery cursor can
lag behind completed tools: after a crash, the missing acknowledgement receives
the existing result. Ordinary session adapters can resume controller state, but
do not claim full conversation restoration.

Before each model segment, the controller saves its initial progress marker.
The completed result and its next action (finish, controller selection, or
another segment) are sealed atomically. Restart applies that saved action before
any new model call, including a crash between saving the result and applying
termination. A completed runtime snapshot whose controller segment is not yet
sealed uses the original marker, not the already-restored end state, to decide
whether this segment made progress. Interrupted execution cannot grant an extra
segment or change the configured rollover/termination rule.

An interrupted measurement is recovered only if `reconcile_trial` returns an
identity-verified result. The built-in journal collector saves canonical evidence
before the surrounding journal commit and checks its execution record, artifact,
batch, authority and hash. Missing or failed evidence is not automatically run
again and is never turned into a zero score. Completion before the canonical
receipt is written remains an uncertain operation requiring explicit review.

## Timeouts and retry

Model request deadlines belong to the runtime, measurement deadlines belong to
the trial controller, and experiment limits belong to the search configuration.
For Pi, `request_timeout_seconds` bounds one provider request and
`timeout_seconds=None` disables the separate whole-session wall-clock deadline.
This does not disable trial or iteration limits, refresh credentials, or make a
blocked Python callback cancellable.
An explicitly configured whole-session deadline remains a hard stop, not a
transient provider failure. It does not trigger automatic session retry.

Checkpointed sessions retry confirmed transient model/transport interruptions
up to `session_retry_limit` (default 3) per session segment. Set it to 0 for an
explicit restart-only policy. Every retry is logged; controller tool failures,
unknown external dispatches, malformed state and configuration/authentication
errors are not retried as if they were transient model failures. A later explicit
process resume gets a fresh retry allowance; no infinite background supervisor
is installed by this library.
An unfinished controller tool also prevents in-process session retry. A later
explicit resume first reconstructs fresh controller state and reconciles its
execution owner; it never repeats the tool against partially changed state.

For a long optimization session, keep the experiment's explicit iteration and
trial budgets while configuring the runtime independently:

```python
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession

runtime = PiOptimizerSession(
    PiOptimizerConfig(
        provider=provider,
        model=model,
        api_key_env=credential_environment_name,
        timeout_seconds=None,
        request_timeout_seconds=300,
    )
)
```

Pass that runtime to `AgentWorkflowOptimizer` with its `SearchJournal` and
`session_retry_limit`. API credentials and explicitly authorized Codex login
credentials follow the same controller protocol; credential acquisition remains
runtime-owned. Other session implementations can implement `run_durable` without
depending on Pi, Codex, a benchmark or a consumer project.

## Storage and migration

The caller must hold the exclusive run lock. Checkpoints, journals and model
history are private controller data, never target inputs or public PR material.
Writes use the repository's atomic replacement and fsync primitive. Corrupted
identity, ordering or result hashes fail before dispatch.

Use the existing resume entry point with the same code/configuration identity.
Old interrupted whole-session journals have no tool checkpoint and cannot be
silently migrated. Existing cached outputs may still be audited separately;
changing a recorded runtime or feedback identity is not a valid resume.
Optimizer checkpoint schema version 2 includes these segment decisions; version
1 checkpoints are refused explicitly rather than guessing their missing action.

The regression suite includes constructed process exits and real pinned Pi SDK
calls against a local fake model endpoint. It tests recovery mechanics, not
model quality or a live provider's entitlement/availability.

Controller continuation includes a lossless authorized view of the pending step,
remaining budget, iteration, active strategy, and pending candidate's metadata.
It carries the values needed to resume decisions without rereading the full
population. Other state paths and all tools remain available. Creating this view
spends no model tool calls or measurements and does not establish new evidence.
The exact prompt is stored with segment metadata before dispatch, so recovery
retains its pre-effect view even after a tool changes state. Completed segments
still use the existing progress and termination checks.


A required revision creates a genuinely new allowlisted artifact. Repeating any
existing candidate is rejected and does not count as a revision or a measurement.
Sequential repair can still require changed alternatives after checks pass;
original comparison tasks and declarations remain frozen, and the controller
retains all measured versions for final ranking. A later worse version does not
replace the best result merely because it is newer.


Revision feedback names the next legal operation and preserves the comparison
parent separately from the outstanding candidate. After a draft, call
`revise_candidate` on the outstanding candidate and evaluate its returned ID;
revisions inherit the original diagnosis and frozen checks. A sequential chain
can measure worse alternatives or unresolved checks while retaining earlier
measured versions for final ranking. Formatting or numerically equal JSON values
are unchanged configurations and do not advance the chain.

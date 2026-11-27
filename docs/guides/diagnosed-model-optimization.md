# Diagnosed SFT/GRPO model optimization

The optimizer agent can now drive target-model training through the same
**diagnose → modify → validate → revise → independently promote** lifecycle.
`AgentModelOptimizer` grants model tools to Pi or another `OptimizerSession`;
`ModelOptimizationController.optimize` owns checkpoint artifacts, budgets,
training effects and final promotion. `run(run_id, request)` remains the existing
single-job entry, with the same independent promotion policy.

This is a model candidate branch alongside `AgentWorkflowOptimizer`'s harness
branch. The caller chooses the branch when binding the optimization target.
Automatic routing or joint mutation of harness files and model weights is not
implemented; this change does not close all of issue #17.

## Controlled lifecycle

1. Evaluate baseline once on a fixed, explicitly authorized training search set.
   Read detached training observations, never held-out examples or results.
2. Record a diagnosis of an accepted measured parent and cite its evidence IDs.
   Declare at least one observable repair output check before training. Preserve
   working outputs with additional checks. Inputs/labels/guidance cannot be checks.
3. `train_model` selects a caller-bound recipe ID. A recipe is a complete
   `ModelTrainingRequest`: SFT selection or complete GRPO groups, task IDs,
   sampling settings, learning rate, microbatches, token limits and update steps.
   The agent cannot supply commands, paths, GPU allocation, credentials or extra
   request fields. Backend compatibility is preflighted when the trainer provides
   `validate_request`; the verl backend does so without starting a process.
4. The existing trainer generates verified checkpoints. Every checkpoint is
   committed with actual parent lineage, request/receipt identities and observed
   cost. Format, tokenizer and chat template remain fixed in this branch.
5. Evaluate the resulting checkpoint on the same ordered search tasks. The
   shared output-check assessor verifies actual observations and input identity.
   An improved aggregate score cannot override an unmet, missing, noncomparable
   or regressed repair/preservation check.
6. `revise_model` trains from a checkpoint awaiting repair. It retains the
   original diagnosis and checks; the base checkpoint and on-policy sampling
   identity are rebound together. SFT/GRPO may switch only through supplied
   recipes. A superseded or rejected checkpoint cannot be selected.
7. `finish` selects an accepted measured checkpoint, or conservatively baseline.
   Only after the optimizer session returns does the controller evaluate the
   frozen incumbent/candidate on the independent protected promotion set.
   Strict improvement with matching evaluator identity is still required.
   Identical content policies relocated to different directories cannot win
   promotion through sampling noise.

`max_repair_attempts=0` means no additional training revision; failed checks
reject the candidate. Model search always enforces declared checks. This differs
from the explicitly feedback-only zero-allowance setting of legacy harness search.
A failed search candidate can still be inspected through `read_evidence`.
A new diagnosis cannot be used to discard the unmet checks of a pending repair.

## Compose existing backends

Bind the baseline, requests, task sets, runtime and immutable model harness
before creating the optimizer. Use disjoint training/search versus protected
promotion task IDs. Sampling and scoring stay in Diana; the verl backend owns weight
updates. A common harness must be supported by every supplied recipe: for example,
the existing native OpenCode adapter supports both SFT and GRPO. The local
single-turn GRPO default and explicit local-model SFT harness have different
backend contracts; do not declare incompatible recipes as if they shared one.

```python
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.diana.models.evaluation import (
    DianaModelEvaluator, DianaModelSearchEvaluator,
)
from alphahebe.optimization.methods.agent import AgentModelOptimizer
from alphahebe.optimization.lifecycle.contracts.training import ModelSearchBudget

# Caller-owned inputs: repository, baseline, sft_request, grpo_request,
# training_envelope, search_envelope, heldout_envelope, harness, optimizer_session.
# Both requests bind baseline; each specifies an authorized training plan.
trainer = VerlTrainingBackend(
    training_python, private_jobs, training_envelope,
    gpu=authorized_gpu, harness=harness, timeout_seconds=1800,
)
search = DianaModelSearchEvaluator(
    repository, private_search, search_envelope,
    task_ids=search_ids, max_new_tokens=128, seed=41, harness=harness,
    project=authorized_training_projection,
    projection_identity={"schema": "caller.training-outputs.v1"},
)
promotion = DianaModelEvaluator(
    repository, private_promotion, heldout_envelope,
    task_ids=heldout_ids, max_new_tokens=128, seed=41, harness=harness,
)
result = ModelOptimizationController(repository, trainer, promotion).optimize(
    "model-search-001", baseline,
    optimizer=AgentModelOptimizer(
        session=optimizer_session, objective="Repair the observed failure and preserve working outputs",
    ),
    recipes={"sft": sft_request, "grpo": grpo_request},
    search=search, feedback=search.feedback,
    feedback_identity=search.public_identity["projection"],
    budget=ModelSearchBudget(max_training_jobs=2, max_training_steps=4, max_evaluations=3),
    max_repair_attempts=1,
)
```

`optimizer_session` can be the existing `PiOptimizerSession`. Its provider/model,
authentication and request/session deadlines remain explicit caller configuration.
See the [Pi runtime contract](../../alphahebe/integrations/pi/README.md).

`authorized_training_projection(records)` receives this search evaluator's native
records. It must return exactly `examples` and `evidence_ids`, one entry per fixed
ordered search task, aggregating repeats explicitly. Each example includes its
actual `task_id`, `public_input`, and authorized measured output fields. References
must be unique nonempty strings identifying the actual observations. For example,
a caller can aggregate native `predicted` values into an `executions` list and
check `executions/0/prediction`. Include labels or human rationale only when the
caller has explicitly authorized them as training supervision. Do not dump raw
records: they can contain scorer metadata, private paths or unapproved fields.
The default protected `DianaModelEvaluator` exposes no `feedback` method.

Projection shape/task identity is verified before observations become usable.
The controller binds the projection identity, retains training evidence privately
and computes its canonical score from execution evidence, never from the
projection. All search/training task IDs must be disjoint from promotion IDs;
harness and runtime identity drift stops the run.

## Budget, history and interruption

`ModelSearchBudget` bounds cumulative dispatched training jobs, requested update
steps and search evaluations. Tool calls and repair attempts have separate bounds.
Failures consume their dispatch reservation. Trainer identity additionally binds
GPU allocation and each job's timeout; a step limit is not a wall-time or cost
estimate. Protected evaluation is a separate final comparison, not part of the
search-evaluation allowance. Unknown usage remains absent, not zero.

History retains tool intents/receipts, diagnosis/checks, training receipts,
checkpoint lineage, search observations, acceptance, selection and promotion.
`ModelOptimizationResult.training_execution_ids` lists every completed training
job; `training_execution_id` is the last completed job (or `None` if baseline was
retained without training). Intermediate checkpoints remain in candidate history.

The caller holds an exclusive run lock and supplies host-owned execution lifetime
for long jobs. This library does not install a supervisor or allocate a remote GPU.
**Automatic model-search/session/training resume is unsupported.** An existing run
is refused before another session/dispatch; in-flight work requires explicit owner
reconciliation. Tool failures stop the pipeline even when a session swallows the
exception. There are no hidden retries or exactly-once claims. Workflow/Pi receipt
recovery remains available for its existing supported harness path.

## Validation boundary

Constructed tests exercise SFT/GRPO selection, actual checkpoint manifests,
multiple training jobs, cumulative budgets, unmet repairs despite improved score,
preservation/input comparability, identity drift, failure/cancellation, duplicate
run refusal, held-out isolation and formal promotion. A real pinned Pi SDK test
uses a local synthetic HTTP model to drive SFT → failed check → GRPO revision →
passed check → finish through the actual tools and schema validation.

These establish implementation behavior, not numerical training correctness,
provider quality or model improvement. The existing numerical training evidence
in [model learning](model_learning.md) is historical; this new agent-controlled
composition needs a separately authorized real SFT/GRPO run on the target host
before claiming new numerical end-to-end acceptance.

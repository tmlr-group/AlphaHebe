# RSI lifecycle

This package owns the shared improvement process. Methods decide how to search;
the lifecycle controls authorized effects, budgets, evidence, candidate identity
and promotion. Agent skill/session orchestration lives in
[methods/agent](../methods/agent/README.md). Text and model algorithms retain
their existing method packages and optional engines remain in `alphahebe.backends`.

| RSI stage | Implementation owner |
| --- | --- |
| Initialize the System | `alphahebe.workflows` assembles recipes, selected providers and initial artifacts; [contracts/](contracts/) and [budget.py](budget.py) validate the shared inputs. |
| Run the Agent | Selected `alphahebe.integrations` adapters execute the target. [feedback.py](feedback.py) binds authorized diagnosis context to reflection calls; [evaluation/batching.py](evaluation/batching.py) retains ordered task feedback. |
| Propose Candidate Edits | [proposal/](proposal/) owns evidence-bound diagnoses, immutable edits, candidate registration and distinct model mutation contracts. |
| Evaluate Candidates | [evaluation/](evaluation/) invokes the bound measurement owner, records evidence and checks repair/preservation outcomes. It does not implement benchmark scoring. |
| Select and Promote | [selection/](selection/README.md) owns parent/frontier selection, ranking, admission and the protected promotion decision. [controller.py](controller.py) and [model.py](model.py) own dispatch authority. |
| Retain State and Experience | `alphahebe.runs` owns durable histories, artifacts' lineage references, journals and receipts. [continuation.py](continuation.py), [run_identity.py](run_identity.py) and [evaluation/resuming.py](evaluation/resuming.py) verify and restore existing execution state. |

## Package map

- `contracts/`: runtime/session/tool protocols, prompt and native-token sampling
  records, training requests, bounded trials and improvement job serialization.
- `budget.py`, `metering.py`: compute accounting and run-ledger-bound calls.
- `controller.py`, `model.py`, `admission.py`: the existing workflow, model and
  asynchronous improvement-job controllers. Their distinct contracts stay intact.
- `strategies.py`, `revisions.py`: frozen phase capabilities and continuation
  policies. Skill text cannot override their executable rules.
- `proposal/`, `evaluation/`, `selection/`: explicit stage collaborators, retaining
  separate workflow/model implementations where their effects differ.
- `_internal/`: shared tool-schema and prompt metering primitives.

## Improver updates and independent audit

Updating the improver is a separate outer operation that changes a versioned
improvement strategy or implementation. The existing Agent driver consumes its
bound skills without modifying its own implementation.

Independent audit belongs outside the search loop: a separately authorized
workflow evaluates frozen versions through Diana on sealed tasks. Existing
protected promotion checks retain their original scope; they are not relabeled
as a full scientific audit of recursive improvement. Protected item-level
evidence never enters proposal feedback.

## Compatibility and recovery

Use the top-level SDK or `alphahebe.api` for application operations. Canonical
module paths are listed above; source tooling can consult the
[module map](../../../docs/migrations/rsi-lifecycle.json).

Resume and Python pickle loading require the implementation and environment
recorded with the run. Preserve record identities, reconcile uncertain effects,
and validate receipts before restoring sessions.

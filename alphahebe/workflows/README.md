# Workflow composition

This directory composes existing search, execution and run-storage authorities.
It does not own model training engines or benchmark task rules.

| Owner | Responsibility |
| --- | --- |
| `fixed/` | Strict recipe configuration, dispatch, execution and receipts. |
| `fixed/tasks/` | Classification, workflow, model and Diana task composers selected by the dispatcher. |
| `numeric/objective.py` | The explicitly admitted numeric objective and its fixed recipe factories. |
| `numeric/jobs.py` | Durable, bounded dispatch and cancellation for numeric jobs. |
| `numeric/adaptive.py`, `numeric/campaign.py` | Numeric capability projection and campaign composition. |
| `numeric/_internal/` | Private numeric publication and process supervision. |
| `improvement.py` | Provider-neutral multi-turn campaign decisions and recovery. |
| `optimize_anything.py` | Generic frontend using Hebe-owned trial authority. |

The numeric capability is an existing product contract with a fixed objective;
its limits and receipt schemas remain explicit. It is kept together so its
policy does not spread into the general workflow framework.

Python factories use their canonical module paths. Historical JSON records can
still be inspected; resuming a history bound to a previous Python source layout
requires that original frozen environment.

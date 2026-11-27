# AlphaHebe module map

| Owner | Responsibility |
| --- | --- |
| [api.py](api.py) | Versioned lazy operations consumed by Core and other frontends. |
| [artifacts/](artifacts/) | Immutable optimization targets, mutations and lineage. |
| [optimization/](optimization/README.md) | Control, search, optimizer decisions, evidence, concrete methods and runtime skills. |
| [workflows/](workflows/README.md) | Fixed/adaptive composition and baseline configuration/dispatch. |
| [runs/](runs/) | Durable histories, receipts, replay and restoration. |
| [backends/](backends/README.md) | Optional training execution and checkpoint publication. |
| [integrations/](integrations/README.md) | External providers and artifact/evaluator bindings. |
| [_internal/](_internal/) | Private package-wide mechanics. |

Use [installation](../docs/guides/installation.md) and the [ownership guide](../docs/architecture/ownership.md).
Canonical module paths changed; existing JSON records retain their meaning.
Historical Python pickles and implementation-bound continuation use their original frozen environment.

# Training backends

Backends own framework allocation, training execution and weight publication.
Method semantics live in [model_opt_methods](../optimization/methods/model); evaluator
and sampling adapters live in [integrations](../integrations/README.md).

| Backend | Responsibility |
| --- | --- |
| [verl/](verl/README.md) | On-policy training, frozen-data SFT/DPO, rollout assembly, durable jobs, checkpoint exports and explicit engine plugins. |
| [megatron/](megatron/) | Independent pretraining, model/architecture registration and checkpoint conversion. |
| [huggingface/](huggingface/) | The separately admitted single-device Apple Silicon SFT path. |

The verl backend is grouped into `runtime/`, `on_policy/`, `offline/`,
`rollouts/`, `checkpoints/` and `engines/`. Its installed Hydra recipes remain
in the stable `alphahebe.backends.verl.configs` package; pin and resource owners
remain explicit. Backend directory names do not grant execution authority.

Custom Megatron architectures and converters are explicitly registered by the caller.
Production registry imports do not register demonstration plugins. See the
[Megatron interfaces](megatron/README.md) for the current extension points.

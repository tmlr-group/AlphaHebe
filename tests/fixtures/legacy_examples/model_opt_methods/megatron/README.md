# Megatron extension examples

These source templates are selected explicitly through the backend's existing
`custom:<module>:<Class>` interface. Add the repository root to the Python import
path when running them. Installed Hebe contains the reusable backend and its
built-in `gpt`, `bert` and `causal_mlp` architectures.

| Extension | Selector |
| --- | --- |
| Dense GPT builder skeleton | `custom:tests.fixtures.legacy_examples.model_opt_methods.megatron.architectures.example_custom:ExampleCustomArch` |
| Decoder pipeline builder | `custom:tests.fixtures.legacy_examples.model_opt_methods.megatron.architectures.myarch:MyArch` |
| Checkpoint converter skeleton, implement its mapping before use | `custom:tests.fixtures.legacy_examples.model_opt_methods.megatron.converters.example_custom:ExampleCustomConverter` |

The former built-in demo selectors `example_custom` and `myarch` have been
removed. Their source builders preserve the previous Transformer Engine layer
construction. Importing an example does not register a backend component.

# Megatron compatibility paths

The canonical runtime and current guide are in
[`backends/megatron`](../../backends/megatron/README.md).

Historical Python leaves forward to the same canonical classes, registries and
functions. Existing module commands still delegate argument parsing to Core CLI.
The two documented `converters/examples/*.json` templates remain available from
this historical resource package and are tested equal to the canonical templates.
For the modeling source copied into exported checkpoints, use the canonical
`alphahebe.backends.megatron.converters` package resources. No duplicate model
implementation is maintained at this historical path.

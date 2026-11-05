# Supported pipeline compatibility

This package preserves the historical CLI, factory references, pickle paths and
exact module identities. It contains no workflow implementation. New callers use
[`alphahebe.workflows.fixed`](../workflows/fixed/README.md) or the versioned
improvement service. `python -m alphahebe.pipeline` still forwards to the same
Core application command.

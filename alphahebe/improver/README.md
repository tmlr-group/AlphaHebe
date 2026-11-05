# Supported improvement compatibility

This package contains public import and pickle compatibility only. Plans,
observations, serialization and tool admission belong to `control.improvement`;
decision orchestration belongs to `workflows.improvement`, and neutral runtime
protocols belong to `search.decision`. New callers use those owners.

Scripted development fixtures are not a product runtime and are no longer
installed here. Source examples and tests use `examples.workflows.fixtures`.
Historical records keep their existing wire schema and implementation identity
checks; these facades do not authorize continuation with a different source.

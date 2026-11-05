# Supported method compatibility

This package contains public import and pickle compatibility only. Concrete
algorithms belong to `alphahebe.text_opt_methods`; cross-artifact composition
belongs to `alphahebe.workflows.optimize_anything`. New callers use those owners.
Historical module aliases resolve to the same objects and globals, preserving
already supported serialized class references and callers' module identity.
The complete retained surface is listed in `docs/migrations/repository-layout.json`.

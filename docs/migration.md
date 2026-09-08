# Independent repository migration

## Provenance

- Source: https://example.invalid/private-reference
- Source PR: https://example.invalid/private-reference
- Source commit: `4709ef52b34a21cd57ec50c7669e787bd0ea56e3`
- Imported paths: `alphahebe/`, `tests/alphahebe/`, `docs/alphahebe/`, `LICENSE`.
- Source code remains in place in AlphaApollo; its history is not rewritten.
- Source license: Apache-2.0, retained in `LICENSE`.

## Ownership mapping

| Existing owner | Standalone owner |
| --- | --- |
| AlphaHebe artifacts, methods, search, control, evidence, runs | Same package and contracts |
| AlphaApollo native Workflow codec and composition | Target-owned codec plus AlphaDiana integration |
| AlphaApollo generation-backed sampling | AlphaDiana-backed sampling adapter |
| AlphaApollo execution and evaluation collection | AlphaDiana runtime/evaluation via pinned submodule |
| Structured-config and source-workspace materialization | Existing AlphaHebe mechanisms, preserved |
| SQLite and content-addressed run storage | Existing AlphaHebe runs package, preserved |

## Pending acceptance gates

- Verify source main for subsequent AlphaHebe changes.
- Verify target refs and rules before publishing.
- Inspect and pin AlphaDiana; add a true Git submodule, not a copied tree.
- Implement and test actual AlphaDiana execution and evaluation integration.
- Port Apollo-dependent tests without losing the behavior they protect.
- Validate configuration and source harness optimization end to end.
- Verify persisted versions and replay in a fresh process.
- Complete standalone documentation, clean installation, CI, review and publication.

## Initial source validation

The source commit's artifact, run, integration, prompt controller, recording and
control contract tests were run in a dedicated Python 3.12 environment: 54 passed.
This is source baseline evidence, not verification of the new runtime integration.

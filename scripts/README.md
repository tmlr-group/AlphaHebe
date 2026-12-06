# Repository tools

Keep this directory for executable entry points and repository operations.
Reusable parsing, workflow and provider behavior belongs in `alphahebe/`;
regression tests belong in `tests/`. A script may bootstrap a source checkout
only when no installed package is available; an installed candidate takes
precedence.

| Location | Purpose |
| --- | --- |
| `run_baseline.py` | Stable validate/run/report command; implementation in `alphahebe.workflows.baselines.cli` |
| `supervise_baseline.py` | Host-owned task continuation through the baseline workflow |
| `serve_codex_proposer.py`, `connect_codex_proposer.py` | Stable commands for the packaged Codex bridge server and SSH tunnel |
| `data/` | Explicit dataset/split preparation tools |
| `runtime/` | Standalone host bootstrap tools which must run before Hebe is installed |
| `distribution/` | Consumer-side verification and installation of exact release artifacts |
| `release/` | Maintainer-only candidate construction, approval freezing and public release cuts |

Do not add task implementations, optimizer adapters, test modules or generated
run records here. Historical release qualification records belong under
`release/qualification/`; runtime records stay in their explicit run directory.
See `scripts/release/README.md` in a maintainer checkout for release operations.

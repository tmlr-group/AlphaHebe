# Independent repository migration

> Historical migration record: the revisions, ownership table and submodule instructions below describe the original repository split. For the current independent-wheel installation and trust model, use the [installation guide](../README.md#install) and [package provenance](package-provenance.md). Do not use the historical checkout commands as current setup instructions.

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
| AlphaApollo generation-backed optimizer sampling | Neutral OpenAI-compatible reflection/proposal transport; target execution remains in Diana |
| AlphaApollo execution and evaluation collection | AlphaDiana runtime/evaluation via pinned submodule |
| Structured-config and source-workspace materialization | Existing AlphaHebe mechanisms, preserved |
| SQLite and content-addressed run storage | Existing AlphaHebe runs package, preserved |

## Capability matrix

| Capability | Independent repository |
| --- | --- |
| Artifact identities, bounded mutations, budgets, search/promotion separation | Preserved; neutral controller regression tests retained |
| SQLite/CAS, attempts, versions, executions, promotions, checkpoint linkage | Preserved without changing stored record schemas |
| Serialized and typed configuration | Shared Diana agent-config codec; native/YAML parity tested |
| Source workspace | Existing pinned source snapshot and mutation logic, with isolated Diana JSON-stdio execution |
| Actual runtime and scorer | Pinned native Diana Runner and scorer exercised for configuration and source fixtures |
| Inspection/export/linked replay | New-process tests cover baseline and candidate; source demo replays after its original checkout is gone |
| GEPA and ComBEE | Real pinned GEPA backend and concurrent ComBEE fixtures passed; neutral reflection transport replaces Apollo transport |
| OptimizeAnything | Generic frontend with explicit GEPA engine; real pinned upstream API smoke passed, evaluator outputs remain in an owned directory |
| AFlow | Real pinned official search controller passed with the new bounded configuration serialization port; source targets require a caller-owned serialization adapter |
| TextGrad / SkillOpt | Real optional upstream packages installed and their existing offline method tests passed |
| Tool artifact/search | Existing documented placeholders only; not advertised as a completed optimizer pipeline |
| Apollo native Workflow codec and execution | Remain owned by Apollo; not copied into this repository |

## Acceptance policy (updated 2026-09-09)

The user explicitly replaced the CI-completion requirement with final-commit
self-validation. Relevant tests, independent installation, native Diana execution
and version reconstruction/replay must actually pass; failures and skips must be
reported. The other migration requirements remain unchanged. CI is retained,
but unavailable hosted infrastructure is reported separately from that local
delivery gate. The original source-checkout integration used
`ALPHADIANA_READ_TOKEN`; that is historical setup, not a current runtime key or
required secret for the artifact workflow.

Current CI fetches approved wheels with its built-in `GITHUB_TOKEN` and
`packages: read`. Each selected private GHCR package must grant this repository
Read access through its Actions access settings. Follow the current
[artifact distribution guide](artifact-distribution.md); no cross-repository
source checkout or custom source-read token is needed. Package access and an
observed hosted pass remain separate from local validation. This guidance does
not change repository or package visibility.

## AlphaDiana pin and discovery

The GitHub main commit observed during migration is
`d82e767486104da65506b46a3c73528542355727`. The current gitlink in `alphadiana/`
and packaged pin advance to `a3fb5a11a94331e67258b723cc8f8eb904b423a0`, which
adds development skills and contribution guidance without changing runtime code.
The runtime import is verified against the current pin before execution; historical
experiment records retain their original revision. See `AGENTS.md` for skill reuse.
The upstream has separate `harness`, `engine`, `benchmarks`, `scorer`, and
`analysis` packages. An older available checkout uses different paths and must
not be treated as the pinned API.

The target repository was verified empty through the GitHub refs API (HTTP 409,
"Git Repository is empty"). A repository-scoped issue search in AlphaDiana for
`AlphaHebe` returned no matches. Source main was resolved to
`6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae`; its latest AlphaHebe-path commit,
`57ec9d0a1938b5bf77dd06cc9c9c59b537313991`, is an ancestor of the chosen source SHA.

## Initial source validation

The source commit's artifact, run, integration, prompt controller, recording and
control contract tests were run in a dedicated Python 3.12 environment: 54 passed.
This is source baseline evidence, not verification of the new runtime integration.

The same 54 tests also passed in the extracted directory without AlphaApollo
installed. Editable package installation and the runs CLI from outside the
checkout passed. The 40 GEPA engine contract tests passed after replacing an
Apollo-specific capability fixture with the equivalent neutral object.

## Test ownership changes (not hidden skips)

- `control/test_workflow_controller.py`: the same neutral controller failure,
  lineage, budget and independent-gate scenarios now use the real bounded Diana
  configuration validator instead of Apollo RunConfig. Apollo role-identity and
  granular prompt constraints are represented by explicit config-slot/model/tool
  isolation tests; Apollo's exact role schema remains tested in the source repo.
- `search/prompt/test_metering.py`: all provider-neutral budget/deadline/accounting
  tests remain. Six test functions that exclusively exercised Apollo
  `GenerationMessageLLM`/`GenerationBackend` were removed from this extracted copy;
  they remain in source SHA above. `tests/integrations/test_openai.py` tests this
  repository's replacement transport for deadlines, ordered concurrency, identity,
  response validation and truthful observations.
- Old `test_alphahebe_config.py`: Apollo-specific composition parsing and
  Circle Packing recipe assertions remain in the source repository. The independent
  equivalent is `tests/integrations/diana/test_configuration.py` (native/serialized
  parity, immutable evaluator envelope, forbidden overrides and artifact authority),
  plus the two actual runtime integrations and executable offline example.
- The absent Apollo AIME example check was replaced with a real, bundled public
  prompt-search recipe whose train/validation rows are read and verified disjoint.
- ComBEE tests no longer import Apollo capability/transport types. Its real
  concurrent fixture uses `OpenAIMessageLLM`; optional GEPA is still needed to run it.
- Installed extra names are now `gepa`, `optimize-anything`, `textgrad`, `skillopt`.

## Standalone validation ledger

Implementation commit `0ae76080282df8547c887a56dd9025c6d293897a` was published to
the target's `main` and independently verified through the GitHub API. Its four
phase commits retain their original hashes; publication used a non-force Git push.

A fresh **recursive Git clone from GitHub**, with no local object cache, produced
that exact HEAD and clean Diana checkout `d82e767486104da65506b46a3c73528542355727`.
README installation in a new Python 3.12 environment passed, and imports resolved
only inside that clone (AlphaApollo was absent). Its base+Diana suite passed
**263 tests, 11 explicit optional-dependency skips**, plus Ruff checks. The optional
methods were separately exercised below and in CI; these skips do not stand in for
the runtime checks. The exact README offline command completed one bounded trial,
independent promotion to score 1.0, durable records and portable export. Its tests
also check source/configuration reconstruction and linked replay in new processes.

[GitHub validation run](https://example.invalid/private-reference)
at the implementation commit passed core jobs on Python **3.10, 3.12 and 3.13**
and the **optional-methods** job, including official AFlow. The only failed job,
`diana-integration`, stopped at the explicit missing-secret check before running
tests. Its integration tests passed locally, but that is not a CI success claim.

The publishing machine's native Git/LibreSSL failed its network handshake despite
valid credentials. A task-local certificate-verifying Python HTTP transport carried
the normal Git smart-HTTP push and recursive clone; it did not use snapshot-copy
publication or embed credentials. No special transport is shipped or required by
AlphaHebe on hosts with working Git HTTPS; GitHub's normal checkout jobs succeeded.

The latest full local suite passed **307 tests, zero skips** on Python 3.12 with
all optional methods installed and `ALPHAHEBE_AFLOW_ROOT` pointing to the official
source pin below. This includes actual Diana configuration/source execution,
new-process replay, failed-worker/descendant cleanup, changed plugin identity,
mutation authority and protected evidence regressions. These historical results
are not a claim that a later commit was tested or that GitHub CI passed. Final
delivery uses fresh self-validation under the updated acceptance policy above.

A separate clean wheel environment (not editable AlphaHebe) passed **17 tests**
from outside the repository with no AlphaApollo import available. Its one skip
is the optional AFlow checkout smoke, which passed in the full environment above.
Both the sdist and wheel built successfully with isolated build dependencies.

Optional upstream snapshots actually exercised:

- GEPA / OptimizeAnything: `gepa-ai/gepa@0632cdb5dcc052e690eab439e1b4a7e3e9cfe407`.
- SkillOpt: `microsoft/SkillOpt@e4ea6a6771e797ef820cdd8bfea64c57e0481065`.
- TextGrad: PyPI `textgrad==0.1.8`.
- AFlow: `FoundationAgents/AFlow@3f457218fc716093fe53f6df8a5d5e6379d66346`;
  the smoke test also verifies the full upstream Python source digest.

These checks use deterministic constructed model/scoring fixtures. They verify
method/backend contracts, not optimization quality on a production benchmark.
Diana's E2E tests substitute only a lightweight target/model, not its Runner or
scorer. AFlow deliberately retains upstream search orchestration while injecting
Hebe-controlled artifact execution; it is not an upstream benchmark-parity claim.

Methods still require explicit task/sampler/scorer and model bindings. The
programmatic `run_prompt_search` interface is preserved; this migration does not
claim an automatic all-harness YAML runner. Tool optimization remains a placeholder.

Review used the source repository's `write-clear-code` ownership/fail-closed rules
and `review-pr` risk-based checklist. Corrections include strict GEPA resume-budget
identity (rather than weakening it to satisfy an obsolete test), owned
OptimizeAnything output directories, forbidden serialized path proposals, and
execution-time checks of recorded implementation/plugin code.

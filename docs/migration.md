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

## Capability matrix

| Capability | Independent repository |
| --- | --- |
| Artifact identities, bounded mutations, budgets, search/promotion separation | Preserved; neutral controller regression tests retained |
| SQLite/CAS, attempts, versions, executions, promotions, checkpoint linkage | Preserved without changing stored record schemas |
| Serialized and typed configuration | Shared Diana agent-config codec; native/YAML parity tested |
| Source workspace | Existing pinned source snapshot and mutation logic, with isolated Diana JSON-stdio execution |
| Actual runtime and scorer | Pinned native Diana Runner and scorer exercised for configuration and source fixtures |
| Inspection/export/linked replay | New-process tests cover baseline and candidate; source demo replays after its original checkout is gone |
| GEPA and ComBEE | Existing engine/reflection contracts preserved; independent neutral reflection transport added; optional upstream validation still pending |
| OptimizeAnything | Existing generic frontend and explicit engine selection preserved; optional upstream API validation pending |
| AFlow | Existing official-upstream search adapter and Workflow method retained; callers still supply its artifact adapter and upstream checkout |
| TextGrad / SkillOpt | Existing methods and optional dependency pins retained; optional upstream validation pending |
| Tool artifact/search | Existing documented placeholders only; not advertised as a completed optimizer pipeline |
| Apollo native Workflow codec and execution | Remain owned by Apollo; not copied into this repository |

## Pending acceptance gates

- Final risk-based code review, negative-path regressions and optional upstream checks.
- Finish standalone documentation and audit inherited notes for obsolete Apollo commands.
- Build/install from a clean environment and validate documented commands there.
- Publish default branch, verify remote SHA, and verify a real recursive clone.
- Configure/run CI; private Diana checkout needs `ALPHADIANA_READ_TOKEN`.

## AlphaDiana pin and discovery

The GitHub main commit observed during migration is
`d82e767486104da65506b46a3c73528542355727`. Its gitlink is recorded in
`third_party/alphadiana`. The actual checkout is initialized and clean, and the
runtime import is verified against this exact Git revision before execution.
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

Latest completed local full-suite run at this work-in-progress point: **253 passed,
3 skipped** (GEPA/OptimizeAnything and TextGrad packages not installed). The source
workflow-search CLI demo and service-free new-process replay subsequently passed
their additional test. These are local development results, not a final-HEAD or CI
readiness claim. Runtime tests use real Diana with explicitly constructed lightweight
harness/model fixtures; no production framework or paid model certification is claimed.

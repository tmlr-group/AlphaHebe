# Native Pi recipe portability validation

This report covers the personal-data and deployment follow-up to PR #47.
It supplements, rather than replaces, the separate
[completed source-RSI/lifecycle validation](pi-source-circle-packing-validation.md).
The original observations below are from 2026-10-27 and remain a record of that
attempt, including its failure. A separate
[2026-10-28 Codex stream validation](pi-codex-stream-validation.md) records the
subsequent repair and completed no-total-time source RSI. No claim of universal
machine, operating-system or account compatibility is made.

## Audit and repairs

No personal username, email, home/workspace directory, proxy endpoint or credential
was found hardcoded in the PR additions. Public project URLs and Git attribution
are not deployment defaults. Recipes use caller-owned Node/SDK/auth references;
paths are relative to the recipe/catalog or expand against the invoking HOME.
The [setup guide](pi-native-program-recipes.md#first-time-setup-on-your-mac)
now includes pinned SDK installation and original Circle Packing catalog
preparation from a caller-owned clean upstream checkout.

The relocated test exposed two actual runtime defects, both repaired without
loosening the sandbox, dependency checks or verifier:

- JSON ASCII escapes in Seatbelt path strings did not match Unicode paths.
  Profiles now retain literal UTF-8; private-file, credential, network, process
  and source-write denial tests remain enabled.
- Resolving a virtualenv executable's leaf symlink selected base Python and
  lost its scientific dependency metadata. Configuration now preserves the
  selected environment path while executable identity/grants remain validated.

Tests also now quote spaced interpreter paths correctly and accept registered
editable or wheel installations without allowing an accidental CWD import.

## Software and packaging evidence

| Check | Observed result |
| --- | --- |
| Full fresh-installed suite with native integration opt-in, explicit Node/SDK and Unicode/space HOME/venv | **2356 passed, 52 skipped in 375.60s** on `c9ffc89`. Skips are not counted as passes. |
| Ruff check / format check and Git diff whitespace check | Passed; 378 Python files formatted. |
| Source, independent relocated snapshot, wheel and installed package comparison | All **252 package files** match, including **237 Python/JSON/MJS runtime files**; no Python source omitted from the wheel. |
| Actual SDK, isolated source Node/broker, Diana, native fixture verifier, changed source and sealed resume under relocated paths | Passed with constructed local provider responses, not a model-quality result. |
| No-effects configuration compilation under registered editable and wheel installations | Passed without credentials, SDK, benchmark assets or runtime dispatch. |

The runtime wheel was built at `b9c6706`; `c9ffc89` changes tests only.
SHA256: `38e819e9ee9f1a0b2130138612f7904c59111ad5e9d8ca36a2d0020c00d68ed4`.

## 2026-10-27 relocated Codex probe: partial, not a completed RSI

A new host-owned bounded run used a separate HOME, virtualenv, source workspace,
relative catalog and output containing spaces and Unicode, from an unrelated CWD.
Both model roles used actual authorized Codex `gpt-6-luna` with `medium` effort.
The new catalog came from an independent clean SkyDiscover checkout at
`0d932b690670a7e544388ad362e9876c8bd256a0`, using the public preparation CLI.

Four search measurements completed through Diana and the unchanged original
square Circle Packing verifier. Baseline selection scored `0.9853931969568483`,
baseline training scored `0`, and changed-source measurements scored `0` and
`0.7893738140417458` (the latter has sum of radii `2.08`, original validity `1`).
These establish real model calls and actual source execution in the moved
environment, not improvement or generalization.

The run then **failed** at its configured 900-second optimizer-session deadline:
`TimeoutError: Pi optimizer session exceeded its deadline`. It ran from
15:22:22 to 15:43:29 UTC. A read-only native sample showed heavy JSON/string
processing in the optimizer Node process. Repeated parsing of growing streamed
tool arguments is a plausible SDK-level explanation, not a proven call-site
profile or a repaired issue. No independent final acceptance, selected export
or completed-run resume occurred in this attempt. Its failed evidence is retained;
the process tree exited and task-owned launch services were unloaded. No deadline,
repair check or protected-evaluation gate was weakened to manufacture a pass.

An earlier attempt stopped before any model call because of the virtualenv-path
defect described above. It remains separate failed evidence. Existing completed
experiments and their environments were not mutated.

## What this does and does not verify

The isolated installation reuses existing pinned SDK/binary/scientific dependency
files read-only through explicit configuration and references an existing authorized
login without copying token values. It tests relocation and packaging, not fresh
internet installation or another person's account entitlement.

Users still need repository/submodule access, their own entitled Codex login,
macOS Seatbelt, matching Node/Pi/Python/scientific dependencies and original assets.
Homebrew external-dylib layouts and Linux/Windows native execution were not
validated. New code/configuration/assets/runtime settings require a new run
identity. Configuration portability and real model execution have been exercised;
this 2026-10-27 relocated probe is **not** evidence of a complete end-to-end RSI pass.

## Subsequent source RSI validation (2026-10-28)

A new, separately identified run completed one actual Codex GPT-6-luna/medium
source Meta-Harness iteration through Pi and Diana in **358.76 seconds**, with no
optimizer-session or launcher total deadline. It retained the individual request,
target, native-program, evaluation, count and resource limits. Five search and
two independent protected executions completed under the original Circle Packing
verifier; changed source actually executed. Independent selection retained the
baseline (`no_change`), not a claimed quality gain.

The [separate validation report](pi-codex-stream-validation.md) distinguishes the
CPU-only stream/parser parity checks from this real RSI result and records the
installed-runtime, CAS/export and cleanup checks. The old response was not
captured, so the parser defect and later success do not prove the exact cause of
the historical 900-second timeout. Neither the old failed evidence nor its run
identity was rewritten.

# Codex streamed arguments and native source RSI validation

This 2026-10-28 engineering check follows the retained
[2026-10-27 failed portability probe](pi-native-portability-validation.md).
It verifies a repaired streaming path and a separate completed experiment;
it does not establish an optimization gain or prove the exact cause of the old
timeout. Source runtime fix: `9695c63815137d50efcafc677cc59b7673642c89`.

## Investigation and fix

The old run saved its last logical model input and a native CPU sample, but not
the unfinished response stream. A hash-verified reconstruction generated the same
100,054-byte request. One real request through the frozen old runtime completed
in 8.835 seconds; its returned controller tool was not executed. This did **not**
reproduce the historical 900-second stall, and was a new model response rather
than a replay of the missing response.

An isolated CPU fixture reproduced a definite performance defect: Pi 0.85.1's
provider and frame reducer repeatedly parse the entire growing JSON tool-argument
prefix. A constructed 35,269-character Unicode argument sent one code unit at a
time exceeded the probe's eight-CPU-second safety bound. Parsing the finished
JSON once took about 0.36 ms. These are software diagnostic bounds, not a new
experiment-session timeout.

The shared trusted runtime now uses Pi's supported per-request fetch hook to
coalesce provisional Codex SSE tool arguments. It keeps interim event cadence
with empty argument deltas and passes the authoritative complete arguments
unchanged. Missing finalization fails closed before successful completion.
Text, reasoning, usage, provider errors and cancellation retain their contracts.
The installed SDK, authentication, outgoing payload, model, effort, tools,
evaluator and permissions are not changed. The new helper's hash is included in
both optimizer resume and source-target runtime identity.

| Offline check | Observation |
| --- | --- |
| Newly captured actual response | 133,691 bytes, 158 original chunks, 252 SSE events. |
| Original versus repaired SDK/frame replay | Final message, tool arguments, usage and decoded frames match exactly. |
| Frame reducer work | 248 frames reduced to 4; all 252 SSE events retain their cadence. |
| Captured-response replay time | 34.50 ms versus 4.32 ms, measured without original network delays. |
| Constructed Unicode, repaired full SDK/frame path | 163.65 ms with exact final arguments. |

The isolated original-prefix probe and repaired full-path timing are not an
exact end-to-end speedup comparison. Private response bodies and credentials are
not published as fixtures.

## Real no-total-time experiment

Run: `codex-source-circle-stream-fix-20261028`.
The new noneditable installation ran on macOS under a single host-owned
LaunchAgent from 08:01:09 to 08:07:08 UTC, exiting zero after **358.761 seconds**.
It used an authorized existing Codex login and exact `gpt-6-luna` / `medium` for
both optimizer and target, pinned Pi 0.85.1 and pinned Diana
`3bdbb66297aae036badfc2c3e272402d2ba6984b`.
No container, VM, GPU or downloads were used during verification.

| Setting | Effective value |
| --- | --- |
| Optimizer-session total deadline | `null` |
| Launcher total deadline | None |
| Individual provider timeout | 180 seconds |
| Target/harness deadline | 240 seconds |
| Generated-program deadline | 60 seconds |
| Per-evaluation/trial deadline | 600 seconds |
| Search budget | 1 iteration, 6 trials maximum, 96 optimizer tools maximum |
| Target budget | 8 model calls, 32 tool calls maximum |
| Recovery | 2 session retries; controller rollover enabled |

The public [source recipe](../examples/pipelines/pi-source-program.yaml) removes
the optimizer total deadline as well, but keeps its more generous existing
per-evaluation and generated-program limits of 1,800 and 600 seconds. It is a
portable starting point, not a byte-identical copy of the private run recipe.
Use your own runtime/auth/asset/workspace paths and new run ID/output. Changing
limits changes experiment identity; never reinterpret or mutate an active run.

Observed execution:

- Five search executions and two independent protected executions completed
  with original-verifier scoring. One invalid candidate legitimately scored
  zero; it was not a fabricated framework fallback.
- Three changed-source executions actually ran a new review turn: four trusted
  broker calls and two submissions versus baseline two calls and one submission.
  Their final submitted Python matched the last review-turn tool payload, not
  the stale first draft; two of the three reviews changed the solver source.
- All seven verifier copies match SHA256
  `672e8f36b18855d721ae3d7adc53883bb97050f2174b95793d306c1c8fbdd6f9`
  from clean SkyDiscover revision `0d932b690670a7e544388ad362e9876c8bd256a0`.
- The optimizer completed 24 responses and 21 controller tools. The largest
  request was 559,275 bytes; observed response intervals were 1.089–15.255 seconds.
  Peak sampled process-tree RSS was 568.8 MiB.

## Result, evidence and limits

Search retained baseline. Consequently both protected measurements independently
reran **baseline artifact bytes**, not a changed-source winner:

| Measurement | Score | Sum of radii |
| --- | --- | --- |
| Protected baseline | 0.9843619971196654 | 2.593793862410318 |
| Protected search selection (also baseline) | 0.9829841945721838 | 2.590163352697704 |

Final outcome was `completed`, `no_change`, not promoted. The selected export,
CAS and current-version pointer agree on the baseline version. An independent
31-check audit verified source execution, all evaluator hashes, canonical
selection/export and cleanup. Seven native-process registries were empty;
owner/pipeline processes exited, cleanup errors were empty and the exact
LaunchAgent was unloaded. No SQLite WAL/SHM remained before the immutable
read-only database audit.

Software checks for the runtime fix included 162 passing focused integration
tests (2 skipped), and a clean-installed full suite with 2,370 passing tests,
56 skipped and one CWD-dependent configuration test subsequently passing from
the repository root. Ruff, formatting, Node syntax and diff checks passed. The
clean wheel SHA256 was
`d907851efa6fad75bc61c4ef2d12a3bb03c059d1be647e6be016fcc829d38567`;
all 238 Python/JSON/MJS runtime files matched source exactly.

An initial wheel accidentally included a deleted module from stale `build/lib`.
Diana correctly rejected mismatched implementation identities. The old build
cache was preserved separately and the wheel rebuilt cleanly; no identity check
was bypassed. Private run evidence, older attempts, their SDKs and environments
were retained rather than rewritten.

This completed run does not certify other accounts, operating systems, binary
layouts, benchmarks, interrupted in-flight recovery or repeatable quality gains.
It does not retroactively establish the missing old response's exact root cause.
For setup, interpretation, history and recovery, start at the
[README](../README.md#run-source-level-rsi-on-macos) and
[source recipe guide](pi-source-program-recipes.md).

## README publication checks

The follow-up README and public `null` optimizer-timeout recipe were checked
without repeating paid model calls or rewriting the completed experiment:

- Full suite from the repository root: **2,371 passed, 56 skipped in 254.19s**.
  Skips cover absent optional algorithm/training dependencies, opt-in native
  checks, and unavailable container/Linux runtimes; they are not passes.
- Focused recipe/configuration/Codex-stream checks: **79 passed**.
- Explicit `ALPHAHEBE_NATIVE_RECIPE_INTEGRATION=1` source recipe suite:
  **24 passed**, using constructed provider responses, not new benchmark results.
- Fresh noneditable wheel installation: all 238 Python/JSON/MJS runtime files
  match source; the documented source-recipe `--validate` CLI passed.
- The offline example, history inspection and source materialization commands
  actually ran. These remain deterministic fixtures, not live-model evidence.
- All 51 local documentation links and 16 shell blocks passed checks. The
  documented LaunchAgent generator produced a valid private plist with the
  intended interpreter/recipe and `KeepAlive: false`; no service was dispatched.
- Ruff, format, Node syntax and whitespace checks passed.

Fresh wheel SHA256 for this documentation update:
`9077b57be156b74710480a7b1ca0aeff0a2a8299ef25760f503072fadd7fc1ac`.

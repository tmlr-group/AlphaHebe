# Native macOS execution and independent budgets

This follow-up to #81 uses Diana PR #224, merged as
`f0cc62b66cdb4ef73be6cfebfabff01a7c5f7738`. The trusted anchor binds every packaged
Diana file to that clean published revision. Its reproducible 0.2.1 wheel has
SHA256 `55dd7a1cc9fe36830bbfd5c98bce9731aa1bfcfb24b68792823103f20ddff428`.
Core 0.1.2 is selected from the reviewed independent artifact combination.

## Delivery and host boundary

Native Pi/DeepSeek process mode now supports this Apple Silicon Mac through
kernel ownership labels, including detached protected executables. Capability
probing fails closed on unsupported private APIs or nested host sandboxes. This
is trusted host execution with lifecycle cleanup, not filesystem isolation. Use
actual installed tool binaries rather than Apple developer shims such as xcrun.
See Diana's native execution documentation for the full boundary.

The consumer regression uses the real Hebe evaluator worker, Pi bridge and a
local executable fixture. A requested 15-second evaluation deadline is tighter
than the 30-second envelope and 60-second native timeout. After the worker is
terminated, Hebe calls Diana's public cleanup port: the detached SIP-protected
`/bin/sleep` disappears, the invocation lease is removed, and an unrelated
process survives. A timeout remains failed evidence, never a measured zero.

The revised `artifacts/ci-combination.json` is verified through the existing
offline artifact fetcher. CI still requires an explicitly preprovisioned bundle
whose manifest matches this revision. The corresponding registry tags in
`ci-registry.json` are reserved delivery names; this Mac-only validation did not
publish OCI carriers or run Linux containers. Stage the matching offline bundle
on a CI runner before invoking its existing workflow. Historical nonselected
package entries are retained; the current Hebe wheel is the explicit candidate
replacement, not the historical manifest's released Hebe artifact.

## Accounting contracts

`run_budget` records conservative reservations before dispatch. Search and
promotion reserve frozen tasks × samples × maximum attempts, independently.
Unused retry capacity and failed/unknown dispatches are not refunded. Completed
journal replay is free; restart retains limits, deadline and reservations.
Reflection counts transport calls, and proposer counts logical proposal sessions;
provider request/turn limits remain separate. These counters do not claim to
measure every model/tool call inside a target episode.

Campaign limits use the existing numeric capability and ImprovementBudget owner.
A child job's entire wall allocation must fit the campaign's remaining time.
Each decision turn is durable before calling the model; failed or interrupted
turns cannot mint new capacity. The exposed numeric decision runtime supports
one turn and does not support training. Unsupported deadlines are rejected.

Native reflection, structured proposal and bounded-chat HTTP requests run in an
owned child process. A peer trickling headers or body bytes cannot reset the
absolute deadline. Redirects are rejected instead of silently adding dispatches
or forwarding credentials. Request credentials travel through unnamed private
files, not command-line arguments. The native transports retain environment
proxy configuration; bounded-chat retains its explicit no-ambient-proxy policy.

## Remaining issue acceptance

Linux and NVIDIA checks are excluded by request. This delivery does not qualify
ALE effectiveness, the full five-method real-target matrix, OpenCode's complete
configuration contract, lifecycle skill routing, or DPO/checkpoint acceptance in
#54. These remain distinct from local configuration and process-lifecycle tests.
#81 remains open for its remaining acceptance criteria.

## Final validation

Package source is `1c73710271610a50240973e2fc41ac4633e94a97`; subsequent report
commits do not change packaged code. The independently installed Hebe wheel has
SHA256 `074d855a827612e0786444e43813b1f122d302bb661e53c924390ae14054f42c`.
All 409 package files match the source archive and installed bytes. Runtime
provenance verification also rejects both direct tampering and a forged RECORD.

- Full provider-upgrade Mac suite: 3,641 passed, 111 skipped; four tests still
  asserted the historical blanket Mac refusal. Those assertions were corrected
  for qualified Darwin and all four passed in the final wheel's affected suite.
- Final wheel affected suite: 505 passed, nine explicit native-image/Podman skips.
  This includes public configuration/preflight, campaign budgets/recovery, real
  numeric HTTP workers, artifact contracts and native outer-timeout cleanup.
- Full Ruff check and format check passed. Optional Apollo/trainer/AdaMAST and
  unavailable opt-in environment checks remain skips, not acceptance claims.
- The real public CLI GEPA run used Pi 0.85.1 / Node 24.22.3 with the local
  Qwen3.8-27B-FP8 model, separate public/held-out arithmetic problems, one method
  step, and native process execution. It recorded three search samples, one
  physical reflection request, and one independent held-out evaluation of the
  unchanged winner. All target answers were 23 with exact-match score 1.0.
  A changed prompt was generated and evaluated; the selected outcome was
  `no_change`, not an improvement claim.
- Target caps were 256 output tokens, three turns and 60 seconds; reflection used
  2048 tokens, reasoning effort `none` and 45 seconds. Outer reservations stayed
  within 6 search / 2 promotion / 4 reflection / 240 seconds. An earlier 512-token
  reflection was correctly rejected as truncated, with no invalid promotion.
- Completed CLI resume left journal, budget and result bytes unchanged. No
  invocation leases remained. See the [portable witness](validation/native-macos-budget-witness.json).

Hosted CI is reported on the PR separately. No Linux or NVIDIA execution was
performed for this validation; OCI publishing and runner provisioning were not
silently substituted for local verification.

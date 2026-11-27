> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../../../docs/guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Pi runtime and role boundaries

`session.py` owns an isolated subprocess lifecycle and bridges only explicitly
granted controller tools. `bridge.mjs` runs the **real Pi coding-agent SDK** loop;
it does not call a monolithic GEPA optimizer or imitate Pi with an LLM request.
The supplied method and diagnosis Skills are fully inlined into the controlled
system prompt. Their exact content hashes, active tools, resolved model, finalized
messages and usage are recorded. No ambient skills, extensions, project files,
settings or saved conversation are discovered.
`checkpoint.py` validates saved message and receipt state without starting Node.

`model_runtime.mjs` is the shared trusted SDK/auth/provider binding used by the
optimizer bridge and the source target's `model_broker.mjs`. Its own content hash
enters runtime/checkpoint identity; changing it cannot silently resume old work.

## Editable source targets

The source runtime is separate from the credential-bearing optimizer session:
`source_target.py` owns an isolated Node child and a trusted model broker;
`source_worker.mjs` loads the candidate's JS/MJS modules without credentials or
network access. Actual Pi SDK sessions use IPC to the model broker, which alone
holds the authorized credential and fixed model/effort. Candidate logs/session
events are untrusted; source provenance, actual broker receipts and final answer
bytes are recorded externally. Budgets count model calls and provider-returned
tool-call blocks, not arbitrary local JavaScript function invocations.

See [the source recipe guide](../../../docs/guides/pi-source-program-recipes.md) and
`tests/fixtures/legacy_examples/integrations/pi_harness/` for application-level workflow/context/tool source.
This is not permission to edit Pi's installed SDK, bootstrap, dependencies,
authentication bridge or evaluator. Source targets use macOS Seatbelt or Linux
bubblewrap with the shared `integrations/_internal/_linux_sandbox.py` boundary. Linux also
requires a C compiler and `libseccomp.so.2`; its packaged constructor installs
thread-only process/network restrictions after interpreter exec and before any
candidate import. Both Node and Python verify the actual restrictions on every
worker, failing closed if the loader ignored them. The compiled policy and
launcher are identity-bound. Unsupported TypeScript and Windows fail explicitly;
no trial-time dependency installation or unsandboxed fallback is used. Existing
trusted optimizer sessions keep the contract below.

Install Node.js >=22.19 and the exact SDK dependency in this directory:

```sh
pnpm install --frozen-lockfile --ignore-scripts
```

For a wheel installation, copy the packaged `package.json` and `pnpm-lock.yaml`
to a dedicated writable runtime directory and run the same command there. Pass
`PiOptimizerConfig(sdk_path=...)` the resulting
`node_modules/@earendil-works/pi-coding-agent` directory. Python import and unit
tests do not require Node or the SDK. No global npm installation is needed.

Configure an explicit provider/model and exactly one credential source:

- `api_key_env`: the name of an existing environment variable. Only its value is
  injected into the SDK subprocess; the invoking process's other credentials are
  not inherited. `base_url` plus `api` can select a compatible custom endpoint.
  Without `base_url`, omit `api`: the builtin model selects its registered API.
  The legacy default `openai-completions` remains accepted in that case, but a
  nondefault API override is rejected instead of being silently ignored.
- `codex_auth_file`: an explicitly authorized Codex auth file, only for the builtin
  `openai-codex` provider. The adapter reads its access token and requires its JWT
  expiry to cover the whole session deadline plus Pi's five-minute refresh margin.
  When the session has no whole-run deadline, the preflight covers the next model
  request plus that margin; it cannot promise that the token lasts indefinitely.
  An access-only, read-only OAuth credential store refuses refresh and mutation.
  It never copies/uses a refresh token,
  refreshes the login, or writes the user's credential store. Expired credentials
  fail before starting the model. Model IDs must exist in the pinned catalog or
  the explicit supplement below; there is no silent model substitution.

### GPT-6 Luna with Codex sign-in

Pi 0.85.1 predates `gpt-6-luna`. The bridge supplements that exact missing model
under `openai-codex`, preserving the builtin Codex endpoint, OAuth and Responses
transport. It does not route a Codex token to the Platform API or change the SDK.
Unknown IDs still fail. `off` explicitly sends `reasoning.effort: none`; use
`low`, `medium`, `high` or `xhigh` for reasoning. Unsupported `minimal` is rejected.

```python
PiOptimizerConfig(
    provider="openai-codex",
    model="gpt-6-luna",
    codex_auth_file=Path("/private/authorized/codex-auth.json"),
    node="/path/to/node",  # >=22.19
    sdk_path=Path("/path/to/node_modules/@earendil-works/pi-coding-agent"),
    thinking_level="medium",
)
```

The supplement uses a conservative local 272,000-token context hint and the
[model specification's](https://developers.openai.com/api/docs/models/gpt-6-luna)
128,000-token output metadata. These are SDK planning hints, not a tested account
entitlement or a server-enforced output cap. Supplement pricing is unknown:
`reported_cost` is `null`, never a claim of zero subscription usage. The bridge
and shared model-runtime digests bind these definitions into runtime/checkpoint identity.

For the bounded Circle Packing harness-search example, pass
`--target pi-harness --provider openai-codex --model gpt-6-luna`
`--target-provider openai-codex --target-model gpt-6-luna`
`--codex-auth-file /private/authorized/codex-auth.json --thinking-level medium`,
together with the existing explicit Node/SDK, benchmark, container and output
arguments. The outer optimizer and inner target remain distinct sessions. Model
availability depends on the signed-in account/workspace; local preflight and
synthetic transport tests cannot establish it. Do not commit the auth file or
include it in experiment exports. A real end-to-end claim additionally needs an
authorized model run and working candidate-container runtime.

If the experiment host requires a proxy, explicitly set `http_proxy` (or the
example's `--http-proxy`) to a credential-free HTTP(S) origin. The setting reaches
both optimizer and target through their fixed runtime configuration, including
Diana's isolated worker; ambient shell proxies are not inherited. The bridge
initializes the pinned SDK's HTTP dispatcher just as its CLI does, retaining TLS
verification. The proxy origin enters session identity, so changing it is not a
silent resume change. Proxy credentials, paths, query strings and SOCKS URLs are
rejected rather than stored in history or sent as model inputs.

`max_tokens` and `context_window` overrides are supported only for custom
compatible endpoints, defaulting there to 16,384 and 128,000. Explicit overrides
for builtin providers are rejected: the pinned Codex transport does not transmit
an output-token cap. Builtin provider limits remain those of the SDK/service;
the adapter's configured whole-session timeout still applies.

Custom OpenAI-compatible endpoints using `openai-completions` or
`openai-responses` may additionally declare `temperature` (`0..2`), `top_p`
(`0 < top_p <= 1`), and `generation_seed` (a nonnegative JavaScript-safe integer).
These values enter the runtime/checkpoint identity and the actual serialized
request; the bridge refuses an adapter that drops them. `generation_seed` is
distinct from a pipeline's `run.seed`, which controls search sampling, not model
generation. The remote model/server must itself support the selected fields;
request serialization does not establish deterministic results or service
entitlement. Builtin providers, including Codex sign-in, and custom Anthropic
endpoints reject these overrides before runtime rather than silently ignoring
them. Unspecified fields are omitted, not replaced with a pretend universal
sampling default. No arbitrary request-body override is accepted.

The tool allowlist is checked against Pi's **actual** active tools before the
first model request. Builtin shell/filesystem tools cannot be granted through this
adapter. This is an agent capability boundary, not an OS sandbox for compromised
SDK code. Model transport still requires network access. Candidate execution needs
the evaluator's independent isolation, not this subprocess working directory.

Controller callbacks execute synchronously and must enforce their own execution
deadlines. `request_timeout_seconds` (default 300) configures the pinned SDK's
actual `retry.provider.timeoutMs` and HTTP idle timeout. It bounds provider
requests rather than Python tool execution; provider transport semantics still
apply. `timeout_seconds` separately bounds the whole Pi subprocess session and
may be `None` to remove that deadline. A session timeout kills the Pi process group but does not pretend a
Python callback was safely cancelled. Tool-call events are delivered to the
journal callback before controller side effects. Any exception aborts the session;
the caller must use its durable journal to decide whether a retry is safe.

For Codex SSE, the shared trusted runtime coalesces provisional JSON tool
arguments. Pi 0.85.1 otherwise reparses the growing prefix on every delta, which
can consume substantial CPU for source edits. Interim events retain their cadence
with empty argument deltas; the provider's full final arguments remain
authoritative and unchanged. Missing final arguments fail closed before response
completion. Text, reasoning, usage, errors and cancellation are not suppressed.
This applies to both optimizer sessions and source-target model calls, without
changing the installed SDK, request payload, or session/request deadlines. The
adapter's hash is part of both runtime identities, so old runs cannot silently
resume under changed streaming behavior.

## Durable optimizer sessions

### Meta-Harness delivery fallback

`PiCodeProposer` accepts `delivery_retries` (default **1**, **0** disables it).
In a Diana optimizer recipe this is `optimizer.proposer.delivery_retries`, beside
`kind: pi` and `runtime`, not a solver setting. The runtime must explicitly set
`max_model_calls` to at most **20**. Delivery retries must be a nonnegative
integer smaller than that total call budget.

The proposer reserves the configured number of calls before ordinary work:
with the default20-call budget, initial work can use19 calls and the one
supplement can use at most the remaining call. An early normal stop can also
trigger that supplement. It continues the same durable public context, parent
source reads and tool receipts, carrying reasoning-only working notes explicitly
because Pi otherwise omits them from an OpenAI follow-up request. It asks only
for completion of the existing proposal through `submit_proposal`, not a new
search or experiment. Compaction, provider retries and closing acknowledgements
all consume the same total budget. Finite session deadlines are not restarted.

Before supplementing, the controller checks its persisted `proposal.json` against
the evaluated parent/file-set contract and the syntax-checked receipt. An already
checked complete proposal survives a recoverable closing interruption without
another submission. Loose source files, partial JSON, rejected syntax and changed
receipt bytes are never adopted as candidates. The proposer has no ambient
filesystem tools; only its granted controller tool can write the delivery receipt.
This policy does not add a fallback for the separate native solver or Codex/JSON
proposer adapters.

Each attempt's checkpoint, dispatch counts and delivery status are retained.
Exhausted model-delivery attempts raise `ProposalRejected`; the Meta-Harness
controller records `proposal_failed`, carries that public feedback forward and
continues the next optimization iteration. Authentication, configuration,
permission/controller failures, exhausted service outages and overall deadlines
remain visible fatal errors. Successful delivery is not promotion: candidates
still follow ordinary independent execution, validation and promotion gates.

`run_durable()` can explicitly continue a saved completed session with
`follow_up`, use a tighter invocation `model_call_limit`, and share an original
monotonic `deadline`. Without a follow-up, completed snapshots retain their cached
return behavior. Provider dispatches are reserved in the checkpoint and ACKed
before transport; a killed request can consume a reservation even if it never
reaches the server, but cannot reset the call counter on resume. Use
`usage.provider_dispatches` for this conservative total, including compaction;
finalized assistant-message counts are not the provider-call budget. Bounded
nonempty legacy snapshots without this count fail closed instead of estimating
away potentially paid requests.

The baseline entrypoint uses the same settings at
`algorithm.optimizer.proposer`. For example (connection/runtime fields are explicit):

```yaml
kind: pi
delivery_retries: 1
runtime:
  provider: openai
  model: YOUR_MODEL
  base_url: http://YOUR_SERVICE/v1
  api_key_env: OPENAI_API_KEY
  auto_compaction: true
  verify_context_tokens: true
  context_window: 131072
  max_tokens: 81920
  compaction_reserve_tokens: 81920
  max_model_calls: 20
```

`require_tool_call=True` is an opt-in completion contract for non-durable
sessions. When tools are granted and the model normally stops without an
acknowledged controller tool call, the same Pi session receives one fixed,
neutral reminder. It must then make a real authorized tool call; ordinary text
is never converted into a call or accepted as a submission. Original messages,
tool receipts and both requests' usage remain in the trace, under the original
session deadline. Model/transport failures, failed handlers and already completed
tool calls receive no reminder. Tool-free planning stages are unchanged. The
Circle Packing example enables this only for the target; its final stage still
requires exactly one validated `submit_answer`. Durable sessions reject the
option before launch because resumable reminder state is not yet supported.

`run()` retains its fresh-session contract. `run_durable()` accepts the same
arguments plus `checkpoint` and a required synchronous `on_checkpoint` callback.
The callback receives a JSON-serializable `alphahebe.pi-session.v1` snapshot and
must durably save it before returning. A callback failure stops the session.
Snapshots contain finalized authorized messages, tool intents and result receipts
by call ID; they are bound to the exact runtime, prompt, system prompt, skills and
tool declarations. A changed binding is refused before any model request.
The provider session ID is preserved. Durable sessions use one stable logical cwd
label in the SDK's rendered prompt; actual process and auth paths remain in their
private temporary directory. The rendered system prompt hash is checked on reopen.
Receipts retain both the model's raw arguments and the SDK-validated arguments
actually given to the handler, since the pinned SDK can coerce schema values.

The bridge restores finalized context through the pinned `SessionManager`,
finishes an interrupted tool round in its original order, then continues without
adding the initial prompt again. Tool intent is saved before Python execution;
its result is saved before Pi receives its ACK. An existing result receipt is
reused without calling the Python handler. If a finalized tool result or final
answer was already saved, no completed tool or model turn is repeated. A completed
snapshot returns its saved answer and usage after binding/receipt validation,
without requiring Node, the SDK installation, or a still-valid credential. Interrupted
model requests have no finalized response and can be requested again. Failed
responses remain in the snapshot but are left out of the retry's model context.
Durable usage counts all finalized assistant responses, including these failures,
instead of only the retry's live SDK context. A request killed before a finalized
response has unknown usage; the adapter cannot invent its cost or token count.
`PiSessionInterrupted` also inherits the provider-neutral `OptimizerSessionInterrupted`
and existing `PiSessionError`. It marks an initialized bridge disconnect or a
recognizable transient provider timeout/connection/408/429/5xx failure. The pinned
SDK only preserves provider errors as text, so unknown failures remain fatal.
An identifiable leading HTTP status takes precedence over message text: only
408/429 or 5xx are retryable, never a 400/401 whose body happens to mention
"500 tokens" or "timeout". Without a status, recognizable connection/timeout
text is the fallback.
Authentication, configuration, checkpoint, allowlist and controller errors are
not marked retryable. The outer controller owns the bounded recovery policy;
there are still no hidden SDK/provider retries.

There is a deliberate boundary: if a tool changed the outside world and died
before its result receipt was saved, the adapter cannot know whether it completed.
The controller handler must reconcile its own durable operation receipt and resume
the operation safely. This is not a claim of exactly-once external execution.
The callback may attach an opaque `controller_cursor` to align the transcript
with the controller's tool ledger; Pi preserves it but does not interpret it.
Candidate pools, RNG state, admission decisions, measurements and experiment
budgets remain AlphaHebe controller state, not Pi session state. Keep both stores
in the authorized run location; neither is GitHub material.

This capability uses the pinned `pi-coding-agent@1.5.0` dependency. It does not
adopt the separate experimental `pi-durable` runtime or upgrade the SDK.

Automatic Pi retries are disabled by default. Explicit `max_transient_retries`
remains bounded by the cumulative call budget. The matched ALE recipe sets this
value to 3 for the optimizer and solver roles. The Pi adapter also retries
transient tokenizer HTTP 408, 429, and 5xx responses, network failures and
configured request timeouts within this limit. Each retry recounts the same
payload before a generation dispatch is reserved. Tokenizer retries are recorded
as `tokenize_retry` events.

With `remaining_context`, a verified count at or above the context window invokes
Pi's bounded overflow recovery. The adapter compacts the conversation, recounts
the rebuilt payload, and resumes with the saved tool results. Restored tool-result
tails also recover recognized provider context-overflow errors. One interrupted
turn gets one compaction attempt. Invalid counts and inadequate serving capacity
remain validation failures.

Callers can enable native
compaction with `auto_compaction=True` and optionally set a positive
`max_request_bytes`. The byte budget is a caller policy, not a claimed provider
limit: it checks the actual serialized provider payload before transport and asks
Pi's native overflow recovery to compact it. If even the summary request or
irreducible input is too large, the session fails rather than sending it or
silently dropping evidence. Native token-based compaction stays enabled too.

Durable snapshots preserve the full recorded messages and tool receipts alongside
Pi's native session entries, including compaction summaries and kept boundaries.
Restore loads those entries instead of replaying the full transcript into active
context. Compaction events and summary usage remain auditable. Changing this
policy changes session identity; an old experiment needs an explicitly verified
recovery/migration, not a weakened identity check or a fresh baseline run.

A custom endpoint without pricing
reports `reported_cost: null`, not zero dollars. Builtin prices are SDK catalog
estimates, not billing receipts. Session events can contain authorized training
data and must remain in the configured protected run store, never in GitHub.

## Optimizer and target are different sessions

The optimizer session receives its selected method Skill, the shared diagnosis
Skill, and the controller's bounded optimization tools. A target session receives
only its bound public task and declarative harness instructions. It does not
inherit optimizer Skills, diagnoses, population history, protected evaluation
results, or the optimizer's tool set. Reusing the trusted SDK bridge does not mean
sharing a live session, messages, workspace, or credential-bearing extension.

For Circle Packing, the bound official EvoX task includes its public
`initial_program.py` seed. It stays visible under the same conditions for all
harnesses and is not a gold answer. The target must generate and submit the actual
program; the optimizer cannot substitute its own solver at the scoring boundary.

The target harness document contains only
`schema: "alphahebe.pi-target-harness.v1"`, `system_prompt`, `stages` (one to three
instruction strings), and `submit_description`. Model/provider,
credential source, runtime bindings, budgets, and tool implementation are fixed by
the caller outside this candidate. `submit_description` changes guidance for the
fixed tool; it cannot create a tool or change its schema or handler. Each stage is
a fresh Pi session, with previous stage outputs explicitly included in its input.
Intermediate stages expose no tools. Only the final stage can call trusted
`submit_answer({"text": ...})`, exactly once. Ordinary final prose is not the answer.
Missing, duplicate, or malformed submission must be visible as a failed target
execution rather than replaced with a guessed answer. The harness limit is 64 KiB;
rendered input, stage output and submitted answer each have a 256 KiB limit.
Oversized values fail rather than being silently truncated.

The document is data interpreted by trusted runtime code, not a JS/TS extension.
Candidate prompts cannot grant filesystem or shell access. A target-generated
program is retained as data and passed to the evaluator's independently isolated
container; never import or execute it inside this SDK process. This keeps model
authentication out of generated-code execution without claiming that the SDK
subprocess itself is an OS sandbox.

Record the target's actual rendered instructions, ordered stages, active tools,
submission, model identity and usage alongside its harness digest. Preserve the
distinction between target-model and optimizer-model cost. For final harness
comparison, run fresh target sessions for both compared harnesses; if search
retains the baseline, re-execute that baseline for its final check. Replaying only
the previously generated programs is a different, weaker check.

See [agent-driven optimization](../../../docs/guides/agent-driven-optimization.md)
for `examples/skydiscover_math_optimization/circle_packing/run_native.py --target program|pi-harness`, the target-harness
acceptance matrix and scope limits. The harness mode exposes `agent.json` as a
proposal view, but stores a real configuration artifact with a fixed schema and
only three mutable harness fields. The program mode has a different mutation
surface. Neither mode claims full issue #17 completion, arbitrary extension-source
optimization, or Pi-callable SFT/GRPO. Optimizer and target model bindings are
explicit; using the same authorized account does not share their SDK contexts.

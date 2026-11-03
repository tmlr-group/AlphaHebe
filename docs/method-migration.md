# GEPA and basic Meta-Harness

Tracking issue: https://example.invalid/private-reference

## What migrated

GEPA/ComBEE already existed in this package. The audit against Apollo commit
`6d1be0e1fe3b5235b10554b0ab2ad5fef06e8aae` found identical reflection, sampling
and batch-controller implementations. Existing engine/test differences adapt
the independent package extra and replace Apollo-specific test transports.
The per-file SHA-256 comparison is in [method-source-audit.json](method-source-audit.json).
Apollo-owned Circle Packing execution and experiment scripts remain upstream.

`GEPAWorkflowOptimizer` connects the existing pinned text engine to a bounded
configuration prompt slot and the workflow controller. Each GEPA metric call
evaluates the **complete training envelope**, which is one aggregate GEPA example.
GEPA's internal validation remains search-visible and uses that same training
envelope. The independent held-out envelope is owned exclusively by promotion.
This composition is not the per-example Circle Packing experiment protocol.
The existing `optimize_text` and `run_prompt_search` APIs remain available for
per-example samplers. GEPA's optional Git pin is unchanged and verified on entry.

### GEPA protocol boundaries

The aggregate evaluation unit is a choice of this workflow adapter, **not a
requirement of GEPA or Hebe's lifecycle**. The current `SearchTrialRunner` call
selects a candidate artifact; its collector owns a frozen training envelope and
returns one score for that entire execution. Consequently, this adapter supplies
one synthetic GEPA example and charges each complete-envelope evaluation as one
training trial. Hebe's lifecycle requires ownership, identity, budgets and a
separate promotion boundary; it does not require aggregating examples.

| Review point | Current behavior | Boundary |
| --- | --- | --- |
| Evaluation unit | One GEPA metric call evaluates all configured training tasks and returns the envelope score | A scoped workflow adapter, not upstream task-level selection or evaluation semantics. |
| Task context | The synthetic sampler `problem` does not select a task. Diana receives the original problem strings from the frozen training envelope | Original solver inputs are preserved, but individual task context is not the GEPA example input in this adapter. |
| Reflection feedback | Reflection receives the envelope score plus per-task scores and projected problem, prediction and trajectory records | Supports feedback-driven prompt reflection; does not reproduce the full upstream example-level interface or establish equivalent search quality. |

Restoring task-level semantics in this workflow would require explicit task-scoped
execution identity, journal requests and budget accounting while retaining the
independent promotion envelope. Merely forwarding the sampler's `problem` string
would not change which tasks the existing collector executes. The direct
per-example GEPA APIs above remain available; this CLI does not claim that mode.

The feedback projection intentionally excludes evaluator ground truth, scorer
rationale/metadata and raw private records, and never includes held-out tasks.
This is an allowlist of result fields, not a recursive redactor of arbitrary
text in authorized training problems, predictions or agent trajectories.
Those protected-evidence restrictions are lifecycle requirements. The use of one
aggregate example and the precise training-feedback representation are adapter
choices. Per-task scores and projected traces provide observed outcomes for
reflection, but integration tests demonstrate their delivery and isolation, not
that this projection is as effective as the full upstream feedback protocol.

### Meta-Harness protocol boundaries

`MetaHarnessOptimizer` is a **scoped Pi/TypeScript adaptation**, not a full
reproduction of the upstream Meta-Harness protocol or experiments. It adapts the basic search loop from
[Stanford Meta-Harness](https://github.com/stanford-iris-lab/meta-harness/tree/44b9942127847f7421db70d8c7e48407f09a3c70).
It evaluates a baseline, supplies the evaluated population and training traces
to a code proposer, evaluates one proposal per iteration, and updates per-task
and overall frontiers with strict improvement (ties keep the earlier candidate).
Invalid candidate edits are recorded with their rejection reason and proposal rationale;
search continues with the remaining iterations. Rejected candidates are not eligible
parents or frontier winners. Valid proposal rationales and outcomes are also included
in later proposer feedback. Storage, evaluator and unresolved-dispatch failures still
stop the run rather than becoming candidate-rejection feedback.
The selected search candidate goes through the existing independent promotion gate.
The proposer may select any evaluated parent; source versions record that lineage.
The final gate version is a child of the incumbent and its method checkpoint
records the selected search candidate and parent.

The local `~/projects/meta-harness-for-pi` source package informed Codex process
invocation and mount isolation. Its source hashes are recorded in the audit.
Its proposer memory, mandatory analyzer/implementer sequence, baseline-only
parent policy, experiment task split, automatic repair and checkpoint rewriting
are **not** included.

The generally applicable procedure from the pinned upstream
[proposer instructions](https://github.com/stanford-iris-lab/meta-harness/blob/44b9942127847f7421db70d8c7e48407f09a3c70/reference_examples/terminal_bench_2/.claude/skills/meta-harness-terminal-bench-2/SKILL.md)
is retained: compare successful and failed training trajectories, propose one
falsifiable mechanism, predict correctness/efficiency effects, and validate the
implementation before submission. If a class of traces is absent, the proposer
must acknowledge that gap. Candidate code must generalize without task-specific
branches, answers or hints.

For Pi, the proposer stages exact candidate bytes under its writable checks directory,
runs the supplied read-only `check_pi_syntax.mjs`, and runs a focused local check
using a mocked Pi API when needed. The syntax helper strips TypeScript types and
parses the resulting JavaScript with `vm.SourceTextModule` in the same Node process
(without linking/evaluating the candidate or spawning a child checker); Node 24.14.0's direct `--check file.ts` did not reject
our malformed TypeScript probe. Only TypeScript files have types stripped; unsupported non-erasable syntax is a
check limitation, not proof of a Pi load failure. An earlier subprocess-based checker encountered `spawnSync EPERM` in an actual
Codex session despite passing outer-namespace tests; the in-process parser avoids
that observed failure path. Its content digest is part of proposer identity.
The rationale records trajectory evidence, hypothesis, local commands/results and
limitations. Local checks do not run benchmark evaluations or replace Diana's actual
Pi execution, outer mutation validation or held-out gate. A mock/syntax pass does
not prove real extension loading; missing checks must be reported honestly.
The upstream MIT notice is retained under
`third_party/licenses/meta-harness.txt` and included in built distributions.

The first Meta-Harness artifact is an allowlisted Pi TypeScript extension. This
is a narrower search space than the original full Python AgentHarness. Neither
this port nor the demo claims a reproduction of paper results or improved quality.

The scope choices have separate reasons:

| Upstream/reference feature | This integration | Reason and fidelity limit |
| --- | --- | --- |
| Terminal-Bench reference analyzer and implementer subagents | One Codex proposer performs analysis, implementation and local checks | Deliberate proposer configuration; Hebe's lifecycle does not require collapsing the roles. The analysis/check requirements remain, but the subagent procedure is not reproduced. |
| Proposer-memory treatment in the local Pi reference | Each proposal receives evaluated population, observations and frontier; no separate persistent proposer memory | Deliberate scope choice. Durable execution journals support recovery and evidence, not the reference's proposer-memory treatment. |
| Arbitrary Python `AgentHarness` code in the Terminal-Bench reference | One allowlisted Pi TypeScript entrypoint in the current CLI | Deliberate runtime/search-space restriction, not a general Hebe artifact limitation. Changes to the Python harness, its dependencies or runtime are outside this adapter. |
| Original benchmark/search loop | Hebe owns search execution records and independent promotion; Diana executes and scores explicitly configured tasks | Execution ownership, protected evidence and replay identity are lifecycle requirements. The choice of Pi/custom tasks and the tiny GSM8K smoke are scoped demonstrations, not reproductions of the original benchmark protocol. |

The common method behavior retained here is population search, evaluated-parent
selection, successful/failed trajectory analysis, one falsifiable mechanism per
candidate, local implementation checks, strict-improvement frontiers and external
evaluation. A claim of full upstream protocol fidelity would require additional
proposer, runtime and benchmark work beyond these delivered capabilities.

## Run a bounded demonstration

Install the base repository and pinned Diana as documented in the root README,
then install the optional GEPA backend:

```bash
python -m pip install -e '.[gepa]'
```

The demo requires the immutable native Pi image described in
[native-harness.md](native-harness.md). Set `PI_IMAGE` to its full `sha256:...` ID.
Output paths must be new. Each command runs one iteration, an independent gate,
exports the selected artifact and performs a linked replay while its fixture
model server is alive:

```bash
python examples/methods_demo.py --method gepa --fixture --image "$PI_IMAGE" --output runs/gepa-demo
python examples/methods_demo.py --method gepa --combee --fixture --image "$PI_IMAGE" --output runs/combee-demo
python examples/methods_demo.py --method meta_harness --fixture --image "$PI_IMAGE" --output runs/meta-demo
```

These use real method orchestration, GEPA where selected, Diana and Pi containers,
with deterministic model/proposal fixtures. ComBEE's demo uses sequential
reflection with duplication factor one; existing concurrent ComBEE tests exercise
its separate transport contract.

For a real Codex proposer with the deterministic solver, additionally pass
`--codex --proposer-base-url URL --proposer-model MODEL --proposer-key-env ENV_NAME`
to the Meta-Harness command. Codex requires Linux, Bubblewrap, Node and an npm
Codex installation under that Node prefix. The adapter uses an explicit
Responses endpoint and key environment variable, or an explicitly selected
`auth_file` containing an existing Codex ChatGPT login. The latter maps only that
file read-only; it cannot refresh or modify the host login. It never implicitly
inherits host configuration, history, skills or projects. The CLI flags were checked
against installed Codex `0.153.4`.

To use that existing login in the demo, replace endpoint/key options with
`--proposer-auth-file ~/.codex/auth.json`, retaining `--proposer-model MODEL`.
If this host requires an outbound proxy, explicitly supply
`--proposer-proxy-env https_proxy` (or another configured variable name).
The adapter does not inherit proxy variables implicitly. Authentication-file
mode retains the CLI's built-in retry behavior inside the hard proposer timeout.

For real solver and proposer calls, omit `--fixture`, pass the three proposer
options above, and supply `--solver-base-url URL --solver-model MODEL
--solver-key-env ENV_NAME`. The solver URL must be reachable from the Pi
container. GEPA reflection uses a chat-completions endpoint; the Codex proposer also
speaks chat completions (`wire_api = "chat"`) so self-hosted OpenAI-compatible
serving works — endpoints that only implement the Responses API are not
compatible.
Live demonstrations make model calls and are bounded to one iteration, at most
six GEPA training evaluations or two Meta-Harness training evaluations, plus
the independent gate and one replay. This is an integration exercise.

## Real API and benchmark smoke

`examples/benchmark_smoke.py` evaluates the first two official GSM8K training
rows and first two test rows, downloaded at an immutable upstream revision and
verified against full-file SHA-256 hashes. It uses the custom-task interface to
preserve an explicit training/held-out split. The solver and proposer are real
models; there is no fixture response or synthesized benchmark answer.

```bash
python examples/benchmark_smoke.py --method gepa \
  --image "$PI_IMAGE" --dataset-cache runs/datasets --output runs/gsm8k-gepa \
  --solver-base-url "$SOLVER_URL" --solver-model "$SOLVER_MODEL" \
  --solver-key-env SOLVER_API_KEY \
  --proposer-base-url "$PROPOSER_URL" --proposer-model "$PROPOSER_MODEL" \
  --proposer-key-env PROPOSER_API_KEY
```

Repeat with `--method meta_harness` and a fresh output directory for Codex/Pi
source search. The script saves dataset provenance and configuration, performs
one search iteration, independent promotion, export, unchanged-journal resume,
separate-process replay and another unchanged-journal resume after replay.
Meta-Harness removes its temporary source checkout before resume/replay;
GEPA uses a configuration artifact. Inspect `smoke.json` for individual scores;
a completed run is a runtime smoke result, not evidence of improved benchmark quality. A tied winner
may legitimately retain the baseline. Calls can consume real API quota; the
method budgets bound complete evaluations, not internal solver tool turns.

For the SJTU service, the documented base is
`https://example.invalid/model-service`; live model IDs must be obtained from its
`models` endpoint. GEPA and Pi use Chat Completions; Codex requires working
Responses tool calls. The basic proposer explicitly disables Codex subagent
tools, including the tool namespace rejected by this service's Responses
conversion layer. CLI metadata for third-party models may be unavailable; this
is reported by Codex rather than replaced with an invented model profile.

Build the current pinned Diana image before live Pi calls. Pi 0.85.1 requires an explicit environment reference
(such as `${DIANA_MODEL_API_KEY}`) in its generated provider configuration; a bare variable
name is sent as a literal key. The credential itself remains in the isolated
runtime environment and is never written into candidate artifacts. Earlier
images with the bare reference work against permissive fixtures but fail real
authentication. Native regression fixtures now validate the Authorization header.
The pinned Diana also defers its optional datasets/Arrow import until a remote
dataset is requested, so custom/native worker startup does not initialize that
stack. Terminal failed evaluations preserve their original sanitized error and
can be inspected after resume without repeating the call.

## Configure an application run

`python -m alphahebe.integrations.diana.optimize CONFIG.json --output NEW_DIRECTORY`
provides an installed-package entry point. Its configuration has exactly six
top-level fields:

| Field | Meaning |
| --- | --- |
| `method` | `gepa` or `meta_harness` |
| `artifact` | GEPA: `kind=configuration` and native `agent`; Meta-Harness: `kind=source`, `workspace`, exact Git `revision`, `entrypoint`, native harness `agent` |
| `search` | Training `EvaluationEnvelope` fields, including `configuration` |
| `promotion` | Separate held-out `EvaluationEnvelope` fields |
| `max_trials` | Maximum complete training-envelope evaluations |
| `optimizer` | Method options below |

GEPA optimizer options are `steps`, `budget` (`ComputeBudget` fields), `engine`
(existing GEPA configuration), and `reflection` (`OpenAIMessageLLM` arguments).
Only `config.system_prompt` can change. Sequential artifact evaluation is
required; the reflection transport can support concurrent ComBEE batches.

Meta-Harness optimizer options are `iterations`, `objective`, and `proposer`
(`CodexProposer` model, base_url, api_key_env, timeout_seconds, reasoning_effort;
or auth_file instead of base_url/api_key_env; optional explicit proxy_env).
The default `proposer.kind` is `codex`. Set `proposer.kind` to
`structured_chat` for an OpenAI-compatible model that reliably returns JSON
but cannot use Codex tool calls; this variant accepts `model`, `base_url`,
`api_key_env`, `timeout_seconds`, `request_timeout_s`, and `max_tokens`.
The controller supplies a private `workspace` to `StructuredChatCodeProposer`
for durable requests, bounded format-repair attempts, exact source bytes and
host Node syntax checks without Bubblewrap. The fixed checker only parses the
submitted source: it does not link imports or evaluate candidate code. This is
not an OS sandbox; the proposer identity records `none-parse-only-v1` so earlier
Bubblewrap runs cannot be resumed as the same execution setting. The Codex
proposer still requires Bubblewrap because it runs model-directed tools.
Direct Python callers must also supply
that workspace. It submits one complete replacement file set through the same
source validation and independent evaluation gate. Syntax parsing is not a
mocked behavior test or actual runtime-loading evidence; successful generation
alone is not a promotion claim.
The training budget must cover the baseline plus all requested iterations.
Only the declared entrypoint can change; file additions, removals and other
source edits are rejected. The CLI requires a dedicated single-file extension
Git tree so its portable artifact cannot inadvertently include unrelated data.
The programmatic file adapter projects only allowlisted source from a larger
snapshot and leaves other bytes unchanged. Candidate execution remains in the native harness
container; the proposer does not run evaluations.

The optimization CLI accepts three frozen split protocols: explicit `custom`
task lists with disjoint training and promotion IDs **and problem strings**,
ALE-Bench with public-seed search and private-seed promotion on one problem
set, and EvoX problems with train/test evaluator modes on one pinned checkout.
Other Diana benchmarks remain available through its programmatic APIs; complete
TB2 and Circle Packing experiment adapters are not part of this initial CLI. The demo saves its exact
configuration under `private/config.json` as a concrete reference. Fixture
configuration contains an ephemeral server URL, so it is not a persistent
service configuration for a later process.

## History, restart and boundaries

- `history/` contains CAS artifacts, attempts, search/promotion executions and
  promotion decisions. Public inspection does not reveal protected evidence.
- `private/search-result.json` records the method frontier/observations and call
  journal digests; it is linked to the repository's high-water mark as a method
  checkpoint. `private/` also contains the evaluation envelopes, journaled
  evidence and a local protected-history access token. Do not publish it.
- `summary.json` identifies the selected version and original promotion execution;
  `selected/` contains the portable artifact export.
- Codex receives a read-only JSON projection of training problems, predictions,
  scores and agent trajectories, plus the candidate population. It receives no
  evaluator ground truth, scorer rationale/metadata, promotion tasks, host paths
  or writable source checkout. Its input is read-only in a minimal mount/PID
  namespace; credentials come only from the explicit proposer variable or the
  explicitly selected read-only auth file.
- The call journal is outside the proposer namespace. Raw Codex JSONL events,
  stderr, exit status and observed usage are retained privately. Missing usage or
  cost remains unknown. The provider may have internal behavior unobservable to
  the CLI; the adapter does not claim physical request counts from logical events.

For a stable real service configuration, repeat the installed command with
`--resume`. It validates configuration, source/runtime identities, GEPA dependency
identity and recorded evidence. It reconstructs method control flow from completed
calls without repeating those model/evaluation calls or consuming new trial slots.
The source checkout can be absent: the baseline comes from CAS. GEPA workflow
restart uses the call journal, not a second `gepa_state.bin`; direct text-engine
checkpoint support is unchanged. Reflection journals retain the transport request ID
and available observations, including usage and physical attempts. Unknown accounting
stays unknown; single-call transports retain sequential partial-failure accounting.

GEPA's remaining wall-time budget passes through training trials and evidence collectors
to the Diana worker, bounded by the frozen evaluation timeout. Preparation time is
subtracted before waiting for the worker; expiry kills the execution-owned worker and
triggers native cleanup. Scheduling and cleanup can add latency after the deadline.
The effective timeout is recorded privately in `execution.json`, without changing the
frozen evaluator identity. On resume, completed journal entries are reused even though
the newly computed remaining time differs.

An unfinished dispatch is deliberately blocked, since the system cannot know
whether a disconnected model or evaluator completed. It never automatically
reruns, rewrites or repairs such an execution. Changed identities require a new
run. Concurrent writers are rejected using an exclusive run lock. Explicit replay
uses the existing Diana replay command and creates a **new linked execution**.
Original artifacts and scores remain immutable.
Later resumes still bind cached evidence to the original execution; linked
replays, regardless of their status, do not replace or duplicate that dispatch.
Completed GEPA searches also seal their selected prompt, search record and ordered
training samples in the method journal. Resume revalidates those cached samples
and restores the same result without rerunning GEPA under a fresh clock. A search
that stopped at its wall-time limit cannot gain more evaluations during resume.

## Verification

Focused tests cover real pinned GEPA/ComBEE with Diana, history and frontier,
parent lineage, mutation bounds, split isolation, no-call restart, namespace
isolation, timeout cleanup and new-process replay. Native tests need
`ALPHADIANA_NATIVE_IMAGE`; live Codex additionally needs
`ALPHAHEBE_CODEX_SMOKE=1`, `ALPHAHEBE_CODEX_KEY` and an available Responses service
(`ALPHAHEBE_CODEX_BASE_URL`, `ALPHAHEBE_CODEX_MODEL`). These optional conditions
are explicit skips rather than claims of live acceptance. Final-commit test and
installation evidence is recorded on issue #2; historical checks do not certify
later commits.

The live test also accepts `ALPHAHEBE_CODEX_AUTH_FILE` instead of API-key
authentication, and `ALPHAHEBE_CODEX_PROXY_ENV` for an explicit proxy variable.

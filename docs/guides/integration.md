# Integrations

Install providers for the selected route using the
[compatibility requirements](../reference/compatibility.md).

## Diana: evaluation and native capture

`alphahebe.integrations.diana` uses `DianaAgentConfigCodec` for target configuration,
`EvaluationEnvelope` for the frozen workload/scorer/runtime binding and
`DianaExecutor` for execution. Hebe checks task/sample counts and evidence identity.
Search and promotion have separate visibility and budgets.

Verify the installed Diana wheel against Hebe's
[selected approval](../../alphahebe/integrations/diana/approval-20261129-9ff99826.json)
outside source trees. The parent and isolated worker must resolve the same
approval, measured provider and Hebe implementation. `DianaTrainingSampler`
captures native tokens; model sampling also
requires a content-bound checkpoint, sampling plan and native runtime profile.

## Pi and OpenCode: two roles

- **Evaluated target:** configure through Diana's public validators, with a pinned
  executable/process root or immutable image, endpoint and episode limits.
- **Optimizer decision session:** Hebe's `integrations.pi` uses its own pinned
  SDK/Node dependencies and request identity, separately from target containers.

Native process ownership is not filesystem isolation. Check container networking
in the actual run environment. Runtime-loaded [Pi](../../alphahebe/integrations/api_docs/pi-1.5.0.md)
and [OpenCode](../../alphahebe/integrations/api_docs/opencode-1.3.2.md) API documents
describe proposal contracts; they do not install the harness.

## Apollo: completed native trajectories

Call `alphahebe.integrations.apollo.training.project_training_batch` with a
`SamplingPlan`, native-runtime API v1 results and scores keyed by
`(task_id, sample_index)`, expected Core provenance and the algorithm.
It checks terminal/untruncated trajectories, original tokens, request/sample
identities, policy provenance and sampling settings.

The caller owns scores and authorization. Projection neither runs tasks nor
synthesizes logprobs; an SFT-compatible batch may fail on-policy requirements.

## Apollo: optional fixed-solver tools

`integrations.apollo.tools.ApolloPiTools` is selected by `run_naive.sh` with
`HARNESS_BACKEND=apollo_pi`. It requires Hebe's `apollo-tools` extra, a separate
measured Apollo wheel environment with `mcp`, `APOLLO_PYTHON` and the measured
package digest. It enforces tool/session limits and checks the closed receipt,
without falling back to Pi-only. Qualify actual sandbox execution on the platform.
See [fixed solution settings](quickstart.md#fixed-harness-solution-evolution).

## Local Codex login and server handoff

`codex_remote` uses the existing ChatGPT login on the Mac while Hebe and Diana
remain on the solver host. Only the existing public `ProposalRequest` projection
and candidate files cross the bridge. Login files and private judge evidence
stay with their owners. No separate model API key is required; the tunnel uses
an independent random capability. Install the candidate's Hebe package on both
machines. The Mac needs Codex with its matching Code Mode host, Node, Seatbelt
and the `codex-local` extra (`psutil>=7,<8`).

On the Mac, start the service, which remains idle until a proposal arrives:

```bash
native_root=/absolute/private/codex-proposer
python -I scripts/serve_codex_proposer.py \
  --workspace "$native_root" --token-file "$native_root/bridge-token" \
  --descriptor-file "$native_root/bridge-local.json" --port 48137
```

The service reads `~/.codex/auth.json`; `--auth-file` selects another owner-only
native login file. `--check` validates setup and exits without generation. The
trusted broker alone uses the login; Codex tools receive a proposal-scoped dummy
credential. The native auth manager refreshes an expiring login. Context and
compaction defaults are unoverridden, and CLI/helper/Node/provider identities
are frozen in the descriptor. Changed runtime files require a new descriptor.

In another Mac terminal, install the **bridge capability and descriptor only**
on the server and maintain the SSH reverse tunnel:

```bash
python -I scripts/connect_codex_proposer.py --host gpu-host \
  --descriptor-file "$native_root/bridge-local.json" \
  --token-file "$native_root/bridge-token" \
  --remote-root /absolute/private/server-bridge --remote-port 48137
```

Reconnects reuse identical bindings and refuse conflicting files. Both ends bind
loopback, authenticate requests and reject redirects. Before dispatch, the client
checks the descriptor's identity, model, effort and budgets. For unattended runs,
use a host-owned supervisor for both processes and keep the Mac available; these
foreground commands establish a manual session only.

On the solver host, load the prepared solver/judge environment and select the
ordinary task launcher:

```bash
export CODEX_BRIDGE_CONFIG_JSON=/absolute/private/server-bridge/bridge.json
export CODEX_BRIDGE_TOKEN="$(cat /absolute/private/server-bridge/bridge-token)"
bash examples/ale_bench/run_meta_harness.sh validate
```

Formal math/ALE and engineering optimization recipes default to this bridge.
`validate` needs no live bridge or capability. An explicit `PROPOSER_KIND=codex`
retains the API route with `PROPOSER_BASE_URL`/`PROPOSER_API_KEY`; missing local
setup never falls back to it automatically.

### Budget, isolation and recovery

Each proposal has a hard **20 upstream model-request** limit, shared by retries,
delivery and compaction. ChatGPT plan inference does not support
`max_output_tokens`. The selected `output_budget_policy=observe_then_reject`
therefore counts generated tokens, including reasoning, after each response.
Exceeding **32,768** stops the proposal and rejects its candidate even when a file
already exists, recording the actual excess. It cannot truncate the last response
at exactly 32,768. Unknown usage conservatively closes the allowance and remains
unverified; it never refills. See the [official limitation](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations).

One concrete Mac Seatbelt policy covers app-server, Code Mode and tool processes.
Codex's supported `externalSandbox` turn policy delegates enforcement to this
boundary because macOS cannot nest Seatbelt. Tools read only explicit inputs and
software, write only their job directories, and reach only their local model
broker. Real login files and other experiments stay unreadable. Mandatory managed
Codex policy remains loaded; no OS policy is patched or suppressed.

Scopes and request IDs have durable intent/result receipts. Completed requests
return saved candidates without generation. Changed input, tampered receipts and
unknown interrupted effects are refused. After disconnecting, inspect the saved
request ID before recovery; the local owner retains the original deadline and
allowance instead of silently replacing work.

## Errors and evidence

Keep raw requests, results and worker/failure receipts privately. Missing evidence
is not a zero score; reasoning-only truncation is not a final answer. Reconcile
unknown effects before retrying; see [recovery](history-and-recovery.md).

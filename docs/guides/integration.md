# Integrations

Install providers for the selected route using the
[compatibility requirements](../reference/compatibility.md).

## Diana: evaluation and native capture

`alphahebe.integrations.diana` uses `DianaAgentConfigCodec` for target configuration,
`EvaluationEnvelope` for the frozen workload/scorer/runtime binding and
`DianaExecutor` for execution. Hebe checks task/sample counts and evidence identity.
Search and promotion have separate visibility and budgets.

Verify the installed Diana wheel against Hebe's
[selected approval](../../alphahebe/integrations/diana/approval-public-48541ff81046.json)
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

`codex_remote` uses the existing ChatGPT login on a macOS or Linux/WSL proposer host while Hebe and Diana
remain on the solver host. Only the existing public `ProposalRequest` projection
and candidate files cross the bridge. Login files and private judge evidence
stay with their owners. No separate model API key is required; the tunnel uses
an independent random capability. Install the candidate's Hebe package on both
machines. The proposer host needs Codex with its matching Code Mode host, Node,
and the `codex-local` extra (`psutil>=7,<8`). macOS uses Seatbelt; Linux/WSL needs
Bubblewrap on `PATH`, enabled user/network/mount namespaces, and
`/usr/bin/python3` for the stdlib-only sandbox bootstrap.

### Codex-specific settings

These are the local bridge's effective settings. Some are study choices, some
are adapter controls, and others deliberately inherit the installed harness.
They do not change the solver's task-level configuration.

| Setting | Effective value | Owner and meaning |
| --- | --- | --- |
| Provider selection | `kind: codex_remote` | Hebe client; the proposer host runs native `codex app-server` |
| Proposer model / effort | `gpt-6.1-terra` / `medium` | Formal study profile; checked against the live descriptor |
| Context window | Native Codex/model default | No `model_context_window` override; identity `context_window: null` means inherited, not unlimited |
| Automatic compaction | Native Codex default | No threshold override; identity `compact_at: null` does not disable compaction |
| Temperature / top-p | No study override | Do not copy the solver's sampling settings to the proposer |
| Model requests / proposal | Hard maximum 32 | Gateway checks before dispatch; compaction, continuation and any retries use the same allowance |
| Generated output / proposal | 65,536 tokens, including reasoning | `output_budget_policy: observe_then_reject`; count the full response, reject above the limit and record excess |
| Proposal timeout | `timeout_seconds: 300` | Adapter default, shared by grouped reflection and delivery attempts; a caller may supply a shorter deadline |
| Delivery attempts | `max_attempts: 3` | Adapter default; no separate per-attempt timeout and no fresh budget |
| Native provider retries | `request_max_retries: 0`, `stream_max_retries: 0` | Adapter disables automatic transport retries; unknown effects require receipt reconciliation |
| Provider wire / streaming | `responses`; `supports_websockets: false` | Local HTTP gateway measures terminal usage before forwarding a response |
| Subagents | `features.multi_agent: false`, `features.multi_agent_v2: false` | Adapter disables extra agents for bounded proposal accounting |
| Approvals / interaction | `approval_policy: never` | Native interactive requests are refused; no host credentials or user input are supplied to tools |
| Sandbox | macOS Seatbelt or Linux Bubblewrap; native `externalSandbox` | One enforced boundary for app-server, Code Mode and tools; Linux unshares the host network and exposes only the Unix budget broker |
| Native home and temporary files | Fresh job-local `HOME`, `CODEX_HOME`, `TMPDIR` | Tools receive staged public inputs and writable job directories, not the real Codex home |
| Authentication | Existing owner-only proposer-host `auth.json` | Trusted broker uses ChatGPT login; native tools receive only a disposable local-gateway credential |

The 32-call allowance counts upstream model requests, not the solver's tool
calls. Delivery attempts only continue work that has not produced a valid
proposal file: each starts a fresh native thread with the same staged files,
allowance and deadline. They do not reuse an unlimited conversation or refill a
failed request. Multiple reflections for one candidate must share a proposal
scope. The service CLI exposes `--timeout` but not `--max-attempts`; the latter
remains the adapter default in this entry point.

The adapter supplies these overrides on its child process; do not put them into
the user's global Codex configuration. Keep Codex and Node available on `PATH` and preserve the Code Mode helper
in its matching shipped CLI package. Their hashes, implementation hashes and
prompt/check-helper digests participate in the frozen identity. An application
update or runtime change requires a new descriptor and binding before more
proposals are accepted. See the [configuration fields](../reference/configuration.md#local-logged-in-codex-proposer).

### Start and bind the local service

On the proposer host, start the service, which remains idle until a proposal arrives:

```bash
native_root=/absolute/private/codex-proposer
python -I scripts/serve_codex_proposer.py \
  --workspace "$native_root" --token-file "$native_root/bridge-token" \
  --descriptor-file "$native_root/bridge-local.json" --port 48137 \
  --model gpt-6.1-terra --reasoning-effort medium \
  --calls 32 --output-tokens 65536 --timeout 300
```

For concurrent experiments, run one bridge with its own workspace, descriptor,
capability and port per task. Give every bridge on the proposer host the same
private `--slots-directory` and `--max-active-proposals 4`. Cross-process kernel
leases admit at most four proposal scopes, including grouped reflection calls.
Other scopes wait before opening their model allowance. The descriptor's
`queue_timeout_seconds` (default 3,600 seconds) bounds admission separately from
the unchanged 300-second proposal deadline, 32 requests and 65,536 output tokens.
The pool records its limit and refuses conflicting limits. Restarting a bridge
does not authorize replay of a request with unknown effects. Supervise all bridge
processes and tunnels on their hosts; preserve each task's receipt directory.

On Linux/WSL, select the **native ELF executable**, not a shell wrapper that
sets host proxy variables. Keep its matching `codex-package.json`, Code Mode
host and resources in their shipped directory structure:

```bash
native_root=/absolute/private/codex-proposer
native_codex=/absolute/path/to/native/package/bin/codex
python -I scripts/serve_codex_proposer.py \
  --workspace "$native_root" --token-file "$native_root/bridge-token" \
  --descriptor-file "$native_root/bridge-local.json" --port 48137 \
  --codex-executable "$native_codex" \
  --model gpt-6.1-terra --reasoning-effort medium \
  --calls 32 --output-tokens 65536 --timeout 300
```

`--codex-executable` is a local service option, not a remote-client field.
When `codex` on `PATH` is already the native executable, the option is unnecessary.
If the trusted broker needs an upstream proxy, export `HTTPS_PROXY` before
starting the service. The sandbox does not inherit that proxy or its credentials;
it can reach only its budget gateway. Do not install a sandbox-disabling shim or
change host namespace restrictions to make a failed startup appear successful.

The service reads `~/.codex/auth.json`; `--auth-file` selects another owner-only
native login file. `--check` validates setup and exits without generation. The
trusted broker alone uses the login; Codex tools receive a proposal-scoped dummy
credential. The native auth manager refreshes an expiring login; a still-expired token after
its acknowledgement is rejected. A revoked login needs interactive sign-in on
the proposer host; never copy another machine's login to work around it. Context and
compaction defaults are unoverridden, and CLI/helper/Node/provider identities
are frozen in the descriptor. Changed runtime files require a new descriptor.

In another proposer-host terminal, install the **bridge capability and descriptor only**
on the server and maintain the SSH reverse tunnel:

```bash
native_root=/absolute/private/codex-proposer
python -I scripts/connect_codex_proposer.py --host model-host \
  --descriptor-file "$native_root/bridge-local.json" \
  --token-file "$native_root/bridge-token" \
  --remote-root /absolute/private/server-bridge --remote-port 48137
```

Reconnects reuse identical bindings and refuse conflicting files. Both ends bind
loopback, authenticate requests and reject redirects. Before dispatch, the client
checks the descriptor's identity, model, effort and budgets. For unattended runs,
use a host-owned supervisor for both processes and keep the proposer host available; these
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

| Binding | Where it is used | Meaning |
| --- | --- | --- |
| `--auth-file` | Proposer service | Defaults to `~/.codex/auth.json`; existing ChatGPT login, regular owner-only file named `auth.json` |
| `--token-file` | Proposer service and connector | Independent random bridge capability; created owner-only by the service |
| `--descriptor-file` | Proposer service and connector | Service writes the frozen profile and identity digest; connector installs a server copy with the remote loopback URL |
| `--remote-root` | Connector | Private absolute server directory containing `bridge.json` and `bridge-token`; identical reconnects reuse them |
| `--port` / `--remote-port` | Proposer service / connector | Explicit local / server loopback ports; they may differ; service port `0` selects an available local port |
| `CODEX_BRIDGE_CONFIG_JSON` | Server task launcher | Path to the server descriptor; required even for offline plan validation |
| `CODEX_BRIDGE_TOKEN` | Server client | Bridge capability, required for execution; this is not a model API key |
| `HEBE_LOCAL_GATEWAY_TOKEN` | Isolated native child only | Generated per proposal scope by the broker; never set it manually or send the Mac login as its value |
| `HTTPS_PROXY` or `https_proxy` | Trusted proposer broker, if needed | Optional upstream proxy; bridge RPC itself bypasses proxies |

Both machines need the same selected Hebe candidate installed. Run these scripts
from that candidate's repository root; `python -I` resolves Hebe from the selected
Python environment. Check `codex --version` and the script `--help` outputs before
binding. `serve_codex_proposer.py --check` with the same required path arguments
checks login/configuration and writes a descriptor without model generation;
it exits and leaves no listening service. This checks configuration and login,
not a native sandbox/tool execution; perform the relevant bounded acceptance
before a long campaign. Start the actual service afterward
and transfer its newly written descriptor, especially when using port `0`.

### Budget, isolation and recovery

Each proposal has a hard **32 upstream model-request** limit, shared by retries,
delivery and compaction. ChatGPT plan inference does not support
`max_output_tokens`. The selected `output_budget_policy=observe_then_reject`
therefore counts generated tokens, including reasoning, after each response.
Exceeding **65,536** stops the proposal and rejects its candidate even when a file
already exists, recording the actual excess. It cannot truncate the last response
at exactly 65,536. Unknown usage conservatively closes the allowance and remains
unverified; it never refills. See the [official limitation](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations).

Codex's supported `externalSandbox` turn policy delegates enforcement to the
adapter's concrete OS boundary. macOS applies one Seatbelt profile because
Seatbelt cannot be nested. Linux/WSL uses Bubblewrap with separate user, mount,
PID and network namespaces, a minimal read-only software/input view, and writable
job directories. A stdlib-only relay inside the network namespace forwards
loopback HTTP to one mounted Unix socket owned by the outside budget broker.
The relay cannot reach host TCP listeners, the Internet, login files, SSH keys,
proxy subscriptions or another experiment's files. The Unix and host TCP broker
listeners share the same lock, request counter, token counter and deadline.
Namespace failures terminate the proposal without unisolated fallback.
Mandatory managed policy remains readable; no host policy is patched or suppressed.

The runtime identity includes the Linux bootstrap implementation, native CLI and
Code Mode host, Node, Bubblewrap and system bootstrap Python. Changing platform
or runtime requires a new descriptor and frozen client binding; a Mac descriptor
cannot silently continue a WSL run. Interactive WSL Codex used to control SSH is
separate from this isolated experimental proposer. Its existence or successful
login alone does not establish bounded-proposer acceptance.

Scopes and request IDs have durable intent/result receipts. Completed requests
return saved candidates without generation. Changed input, tampered receipts and
unknown interrupted effects are refused. After disconnecting, inspect the saved
request ID before recovery; the local owner retains the original deadline and
allowance instead of silently replacing work.

On the server, `iteration-*/intent.json` retains the request ID and scope; the
matching `receipt.json` retains the validated outcome. On the proposer host, the bridge's
`requests/<request-id>/` directory contains the corresponding intent/receipt and
private native job evidence. Inspect `status.json` for allowance usage and
provider usage, and the receipt for admission or rejection. Unknown output
usage is marked unverified rather than treated as measured tokens. Do not delete
these records to force a retry or reuse a conflicted binding directory. A
completed request can be reread; an unresolved request needs reconciliation
before any replacement work. Proposer-host sleep or a lost tunnel is an interruption,
not permission to reset a proposal's allowance.

## Errors and evidence

Keep raw requests, results and worker/failure receipts privately. Missing evidence
is not a zero score; reasoning-only truncation is not a final answer. Reconcile
unknown effects before retrying; see [recovery](history-and-recovery.md).

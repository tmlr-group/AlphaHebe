# Issue 72: original FP8 numeric endpoint acceptance

`scripts/validate_numeric_endpoint.py` is a separately frozen Linux adapter for
fixed and adaptive numeric acceptance. It connects only to the admitted service
at `http://127.0.0.1:19642/v1`; it does not start, stop, replace, convert, or download
a model. Training remains deferred. GPU ownership, live service admission and
final service cleanup belong to its launcher. Port 19642 must be explicitly
admitted; the script never silently selects another service port.

## Input authority

Freeze the script SHA-256 and source revision in the handoff. Supply independently
approved hashes for the combination manifest, live model receipt, and Linux Pi
receipt. Install only the approved Core/Hebe wheels and ordinary dependencies in
an isolated environment. Apollo, Diana, Torch, Transformers, and Core CLI/GUI must
be absent. Complete imported package inventories are compared with the approved
wheels before and after; workers use the same Python with `-I -B` and bind their
implementation identity to the durable job reservation.

The numeric/publication/replay oracles preserve these historical Mac helpers:

- `check_real_numeric_fixed_v11.py`: SHA-256
  `c0b8c9c4ff90e7063783f06194d1a0b9b2f095804501132d564133dceb781e4d`.
- `check_real_numeric_adaptive_v2.py`: SHA-256
  `2a8b4f7f3c098a8e9b3ba34047ad618a6f07905e443f97de900e24fdde84092c`.

Those files, Mac model constants, and historical receipts remain unchanged. This
adapter has distinct source/runtime identities and cannot relabel old Mac proof.

## Live model receipt

Consume the shared `alpha.original-fp8-runtime.v1` JSON: `status: passed`,
`service_live: true`, `non_thinking: true`,
`api_base`, `model: alpha-qwen-original-fp8`, revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a`, context 8192, original FP8 weights,
BF16 activations, observed `execution_path: marlin-w8a16`, TP=2, both approved A100
UUIDs, `snapshot_inventory_sha256`, `inference_lock_sha256`, actual
`runtime_versions.distributions` (including vLLM `0.19.1`), and protocol `probes`.

A live receipt additionally binds positive integer `server_pid` and
`server_start_ticks` (field 22 of `/proc/PID/stat`). A receipt for a stopped
admission process does not admit a later service with the same alias. Identity is
checked before/after. Model discovery uses an isolated child with a ten-second
absolute deadline and one-MiB response cap; redirects and environment proxies
are not followed. The script never terminates the external model process.

## Linux Pi receipt

The hash-bound JSON has schema `alphahebe.pi-linux-runtime.v1` and these fields:

- `node`, `node_sha256`, `node_version: v24.22.2` identify the executable.
- `sdk` identifies the package whose manifest must name
  `@earendil-works/pi-coding-agent` exactly `0.85.1`.
- `sdk_root` contains the complete frozen Linux SDK installation and dependencies;
  `sdk_files` maps every regular file's relative path to SHA-256. Symlinks outside
  this root are refused. Provision the complete dependency tree before freezing;
  a package-only inventory does not establish dependency identity.
- `session_identity` contains exactly `package`, `version`, `bridge_sha256`,
  `auth_bridge_sha256`, `model_runtime_sha256`, `codex_stream_sha256`, and
  `runtime_lock_sha256` from the installed Hebe Pi session. Dynamic URLs/session
  IDs do not belong in this immutable subset. Full session identities are saved
  separately by the run.

No installation, lock regeneration, or dependency upgrade occurs in this adapter.

## Invocation and bounds

Use absolute paths, approved hashes and a fresh directory for each single attempt:

```bash
"$HEBE_PYTHON" -I -B "$RECIPE" fixed \
  --admission "$LIVE_MODEL_RECEIPT" --admission-sha256 "$MODEL_RECEIPT_SHA" \
  --runtime-inputs "$PI_RECEIPT" --runtime-inputs-sha256 "$PI_RECEIPT_SHA" \
  --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA" \
  --wheelhouse "$WHEELHOUSE" --recipe-sha256 "$RECIPE_SHA" \
  --recipe-revision "$RECIPE_REVISION" --output "$NEW_FIXED_OUTPUT"
```

Run `adaptive` with another fresh directory only after fixed acceptance and
resource admission permit it. Both lanes enforce non-thinking, temperature zero,
top-p one, seed zero and at most 1024 output tokens per request. No model decisions
or optimizer edits are injected by the adapter.

| Limit | Fixed | Adaptive |
| --- | --- | --- |
| Optimizer requests/tools | 48/64 | 48/64 for one job |
| Decision requests/tools | None | 12/32 |
| Trials/job measurements | 6/9 | 6/9 plus one campaign baseline |
| Numeric job | 600 seconds | 600 seconds |
| Absolute request deadline | 90 seconds | 90 seconds |
| Outer execution watchdog | 660 seconds | 900 seconds |
| Separate owned cleanup allowance | 60 seconds | 60 seconds |

The streaming gates bound headers, connect, trickle reads, request bytes (one MiB)
and response bytes (four MiB). Requests, terminal SSE evidence, response hashes,
refusals, and cleanup are retained. Cancellation closes only gate-owned sockets.
Existing output is never reused; incomplete streams, changed identities,
unresolved cleanup, or transport errors invalidate an attempt.

## Exact outcome and replay checks

The objective is `10 + (x - 2)^2`, starting at x=0. The product performs its
independent repeat and publication measurements. The adapter reloads the actual
committed configuration and independently checks the formula, parent score,
selected version, exact nine-measurement usage and outcome. Correct incumbent
retention is reported honestly; no optimum is invented or required.

Fixed duplicate submission/readback/reconciliation creates no new model requests
or jobs. Unsupported continuation and changed implementation dispatch are refused
without new effects. Adaptive acceptance requires exactly one actual job and a
subsequent real decision-model request containing its successful measured result
and selected version, followed by a model-authored retain/stop rationale.
A no-job decision is retained but fails the selected adaptive-job acceptance.
A framework one-turn boundary is not presented as model-selected convergence.

Quality improvement is reported separately from mechanical acceptance. Local
constructed HTTP/oracle tests and historical-receipt checks do not demonstrate
Linux, FP8, GPU, training, or full-suite acceptance. Keep the issue open until
its remaining required gates are actually satisfied.

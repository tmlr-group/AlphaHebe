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

## Errors and evidence

Keep raw requests, results and worker/failure receipts privately. Missing evidence
is not a zero score; reasoning-only truncation is not a final answer. Reconcile
unknown effects before retrying; see [recovery](history-and-recovery.md).

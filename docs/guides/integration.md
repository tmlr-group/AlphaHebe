# Connect evaluators, harnesses and trajectory producers

Install only providers required by the selected route. The
[compatibility reference](../reference/compatibility.md) distinguishes version
bounds from exact artifact and runtime admission.

## Diana: evaluation and native capture

The Hebe boundary is `alphahebe.integrations.diana`. `DianaAgentConfigCodec`
serializes the complete target configuration; `EvaluationEnvelope` freezes the
workload/scorer/runtime binding; `DianaExecutor` performs the selected execution.
Hebe validates task/sample cardinality and evidence identity before using scores.

The installed Diana wheel must match Hebe's `pin.json` and independent trusted
file anchor. Verify outside both source trees. Adding a source directory to
`PYTHONPATH` or editing the anchor is not a compatible installation. Search and
promotion envelopes retain their separate visibility and budget boundaries.

`DianaTrainingSampler` is the selected native token-capture adapter, not a text
parser. Model sampling additionally needs a content-bound checkpoint, complete
sampling plan and the appropriate native model/harness profile.

## Pi and OpenCode: two roles

As evaluated target harnesses, Pi and OpenCode are configured through Diana and
its public validators. Declare a native executable/process root or the admitted
immutable container image, model endpoint, token/turn limits and timeouts. Process
ownership is not filesystem/data isolation. A container's networking must be
qualified in the actual run environment, not inferred from one host DNS probe.

Hebe's own `integrations.pi` is a decision-session transport used by selected
optimization drivers. Its pinned SDK/Node dependencies and request identity are
separate from a target container. Do not copy one role's setting into the other
without checking its owner.

For source proposal contracts, the product ships the
[Pi API resource](../../alphahebe/integrations/api_docs/pi-1.5.0.md) and
[OpenCode API resource](../../alphahebe/integrations/api_docs/opencode-1.3.2.md).
These are runtime-loaded resources, not disposable documentation. Their presence
does not install an executable or qualify every upstream release.

## Apollo: completed native trajectories

Use `alphahebe.integrations.apollo.training.project_training_batch` to receive
explicitly selected native-runtime API version 1 results. Supply a `SamplingPlan`,
results and scores keyed by `(task_id, sample_index)`, expected Core provenance
and the algorithm. The adapter checks terminal/untruncated trajectories, original
token capture, sample/request identities, policy provenance and sampling settings.

Scores and authorization are caller-owned. The adapter does not run Apollo,
score tasks, synthesize logprobs or infer permission from possession of a trace.
An SFT-compatible batch can still be rejected by an on-policy consumer. The
retired Apollo-native training launcher/collector is not restored by this adapter.

## Apollo: optional fixed-solver tools

The separate `integrations.apollo.tools.ApolloPiTools` boundary is selected only
by the fixed-solution `run_naive.sh` route with `HARNESS_BACKEND=apollo_pi`.
Install Hebe's `apollo-tools` extra and Apollo's `mcp` extra in a separate measured
wheel environment; provide `APOLLO_PYTHON` and its measured package digest.
The runtime grants only the selected public workspace tools, enforces configured
session/call limits and verifies the closed-session receipt. It never silently
falls back to Pi-only. Model/tool transport startup is not native sandbox
qualification: the chosen platform must actually admit the requested tools.
See [fixed solution settings](quickstart.md#fixed-harness-solution-evolution).

## Errors and evidence

Preserve private evaluator requests, raw results, worker identities and original
failure receipts. Export only an appropriately scoped summary. Invalid or missing
evidence is not a valid zero score; a truncated reasoning-only response is not a
final answer. Reconcile unknown effects before retrying, following
[history and recovery](history-and-recovery.md).

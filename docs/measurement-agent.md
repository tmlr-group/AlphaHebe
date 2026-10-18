# Reference-free measurement agent

This evaluator-owned integration implements workstream A of
[issue #11](https://example.invalid/private-reference).
AlphaHebe owns the judgment protocol and protected evidence. The pinned
AlphaDiana Pi harness owns native agent execution. Neither the Diana checkout
nor its Git pin changes for this integration.

## Ownership and visibility

```text
Evaluation side                         Judge-visible input
------------------------------------    ---------------------------------
Original solver record --allowlist-->   problem, final answer, trajectory,
                                        answer type, attachment references
Private reference answer, identity and
evaluation scope
Ground-truth correctness label                        |
                                                      v
                                        Frozen instructions + model
                                        Pi / direct-call control
                                                      |
                                                      v
                                        binary verdict OR invalid failure
                                                      |
Development measurement -----------------------------+--> Observation (#10)
HLE calibration / hold-out ---------------------------+--> protected report
```

The request boundary rejects undeclared structured fields, including reference
answers and scoring data. The judge and restricted Python tool receive exactly
`problem`, `solver_final_answer`, `solver_trajectory`, `answer_type` and
`attachment_refs`. Request identity, scope and solver-record provenance remain
in the evaluator's private request and trace. The raw-record adapter selects
allowed fields before constructing that request. It does not sanitize arbitrary
model prose: the producer must supply only solver-visible trajectory text. A
solver can discuss an answer in its own reasoning; that is distinct from
evaluator-owned gold or scorer metadata.

The judge's binary output describes the solver answer. Failure to parse or
execute the judge is an **invalid measurement**, with no score. In particular,
`cannot determine` is a protocol violation, not an incorrect solver answer.

## Runtime isolation

The Pi process needs a model transport connection. Its evaluator-owned
extension exposes only the restricted Python tool and blocks native tool
calls. Python code runs in a separate disposable rootless Podman container
with `network=none`, no credentials, no source workspace and no container
socket. Its input is the public judgment request. Blocking network access in
that container is the execution boundary; an instruction asking a model to
avoid network access would not enforce the restriction.

Model transport and tool execution use separate network policies. The normal
native model transport uses slirp networking; machines whose firewall blocks
its host-loopback route can explicitly select host transport. That mode shares
the host network namespace for the Pi model client and trusted extension, and
must be recorded as such. It does not change the Python container's network
policy. The outer Pi container is therefore not described as networkless.

## Calibration handoff

Workstream B owns the final pinned HLE-Verified manifest, solver pool,
ground-truth labels, normalization audit and full accuracy analysis. The sample
unit is one task / solver-response pair. Labels compare the solver's final
answer with the reference using Diana's matching rules; they do not compare
the judge's answer with the reference.

`measurement.calibration.CalibrationManifest` defines the protected handoff:
`dataset_revision` is a full Git revision; `calibration` and `holdout` contain
sample IDs, dataset item IDs, public request SHA-256 digests, boolean
`ground_truth_correct` labels and matching rules. Supported rule identifiers are
`multiple_choice_exact`, `normalized_exact` and `no_answer`. A missing final
answer must have a false label. Item IDs cannot cross splits, including when
several solvers answered the same item. The manifest digest binds labels and
both splits. This interface validates the supplied labels' shape, not their
scientific correctness; B must generate and audit them using the pinned scorer.

Freeze calibration and hold-out membership before execution. Do not run the
hold-out split while changing instructions or runtime configuration. Every
measurement retains its original identity; changing model, reasoning,
instructions, runtime or input produces a different identity. Remote model
outputs need not be byte-identical, so repeated measurements require distinct
execution records.

HLE item-level verdicts, labels, trajectories and errors remain protected.
They must not enter optimizer feedback or checkpoint selection. This follows
the existing [HLE-Verified policy](benchmarks.md#hle-verified). Observation
integration applies only to explicitly declared development measurements.

The proposed scorer location is the AlphaHebe integration boundary, registered
through `EvaluationEnvelope.imports`. This is the downstream-plugin option in
issue #11; the ownership decision and shared-interface acceptance remain for
the issue's human reviewers. No upstream change is necessary for this option.

## Batch semantics

Install the normal `.[dev,diana]` dependencies and the exact Diana checkout as
described in the root README. Provide an immutable native Pi image, a
GPT-5.6-compatible Chat Completions endpoint and credentials through environment
variables. The direct worker and Pi use the same model, reasoning setting and
instruction text. The native Pi runtime adds its own harness/tool context.
Before a result is scored, a direct response's `model` and every completed Pi
assistant message's native `model` must exactly match the frozen configured
model; a missing or different identifier is a provider error. These checks
bind the model identifier visible in the response or native catalog metadata.
A loopback endpoint can echo the requested identifier, so this check cannot
attest to routing inside that endpoint.

Create an evaluator-private configuration before freezing the run:

```python
import json
import os
from pathlib import Path

root = Path("private/measurement")
root.mkdir(parents=True, exist_ok=True, mode=0o700)
config = {
    "model": "gpt-5.6-luna",
    "api_base": os.environ["MEASUREMENT_API_BASE"],
    "image": os.environ["ALPHAHEBE_MEASUREMENT_IMAGE"],
    "reasoning": "high",
    "pi_version": "0.85.1",
    "timeout_seconds": 180,
    "max_tokens": 4096,
    "transport_network": "slirp4netns:allow_host_loopback=true",
    "tool_timeout_seconds": 15,
    "max_tool_calls": 8,
}
with (root / "config.json").open("x") as stream:
    json.dump(config, stream, indent=2)
```

Set `transport_network` to `host` only when that model-transport policy is
intended. `instructions` can be supplied in this private configuration;
otherwise the packaged verification instructions are used. After configuration
is frozen, changing any result-affecting setting or packaged measurement code
produces a different judge identity. Pi's declared version is checked inside
the immutable image. API keys are separate from identity and never belong in
this configuration file.

Supply B's protected `manifest.json` and matching public `requests.jsonl`, then
run:

```bash
python -m alphahebe.integrations.diana.measurement \
  --config private/measurement/config.json \
  --manifest private/measurement/manifest.json \
  --requests private/measurement/requests.jsonl \
  --api-key-env MEASUREMENT_API_KEY \
  --output private/measurement/calibration-run-1 \
  --repeats 3
```

The first runtime accepts text-only requests up to one megabyte. Attachment
references are supported in the shared contract but rejected by this runtime;
no file or URL is silently retrieved. Both answer types are accepted. The
direct control uses one subprocess per request to enforce an overall deadline,
including provider stalls, and does not retry failed remote calls automatically.

`measurement.batch.run_calibration` takes the frozen manifest, the complete
public request tuple and Pi/direct measurement callbacks. Only the public
request, an execution ID and a private output directory cross each callback
boundary. Both arms run three repeats by default. Labels stay in the batch
orchestrator, which computes the small-run summary after measurement.

The output directory must be new. `run.json` records the frozen selection and
run state; `results.jsonl` retains completed per-arm, per-repeat results;
`summary.json` reports valid-only accuracy, invalid rate, conservative accuracy
and false accepts. An arm with no valid measurements has null accuracy. The
CLI must treat that as unsuccessful measurement, even when its invalid records
were persisted successfully. Workstream B's report adds the full confusion
matrix, balanced accuracy, three-repeat consistency, stratification, cost and
latency analysis.

### HLE data and analysis workflow

Workstream B is implemented by `measurement.dataset` and
`measurement.evaluation`. It is pinned to workstream A commit
`72cb2ff88dba0d0ed5254f5af34fb5fa51a4bd8c` and consumes the shared
Observation contract from #10 commit
`191788e4d64095d78619491a3fb220a9e203588d`. It does not change the Diana
submodule pin.

Export the existing Diana HLE `BenchmarkTask` objects as evaluator-private
JSONL rows containing `task_id`, `problem`, `ground_truth`, and `metadata`.
Load them with the existing evaluator-owned `HLEVerifiedBenchmark` plugin. Only
tasks from `skylenage/HLE-Verified` with no attachments and answer type
`multipleChoice` or `exactMatch` enter the pool. The builder validates the
plugin's source and revision metadata and binds the immutable revision into
every request. Supply fixed calibration and hold-out item IDs as JSON arrays.
Solver exports may contain extra evaluator fields; the builder aligns by task
ID (or unambiguous exact problem text) and then uses the shared allowlist
projection, so those fields never enter public judgment requests.
`--solver-record` accepts a Diana result-store directory with `tasks/*.json`,
a JSONL export, or a JSON object/array. Native task files may contain arrays
of multiple responses; all responses are imported.

The v2 protected dataset records each response's `solver_source` and
`source_sample_index`. Source indices are local to one solver run, so OpenCode
sample 0 and ZeroClaw sample 0 are distinct inputs. The builder assigns unique
measurement indices per task in frozen input order, retaining the original
indices only in protected metadata. When a source index is absent, it is
assigned in that source's input order. Duplicate task/source/index triples are
rejected. Use distinct source names for distinct runs and freeze input order
before dispatch. Rebuild older v1 bundles from their original exports into a
new directory; do not relabel existing manifests or reuse their measurements
with the rebuilt requests.

```bash
python -m alphahebe.integrations.diana.measurement.data_cli \
  --tasks private/hle-tasks.jsonl \
  --solver-record opencode=private/qwen-opencode.jsonl \
  --solver-record zeroclaw=private/qwen-zeroclaw.jsonl \
  --calibration-ids private/calibration-ids.json \
  --holdout-ids private/holdout-ids.json \
  --dataset-revision 0bc83643672d4f68a5f89998617a639d85e7318b \
  --output private/hle-measurement
```

The output separates public `calibration-requests.jsonl` and
`holdout-requests.jsonl` from mode-0600 `protected-manifest.json` and
`runner-manifest.json`. The latter contains the calibration manifest accepted
by the batch CLI's `--manifest` option; the protected wrapper is for aggregate
analysis only. Do not copy
the protected file to a judge container. Supplemental correct responses must
use a distinct solver-source name so their metrics remain separately reported;
GPT-5.6 responses are not part of the Qwen pool. The builder rejects a
calibration response pool unless deterministic labels are exactly balanced.

Before the paid run, call `dataset.exact_match_audit(tasks)` and have an evaluator
fill each sampled row's `label_noise` boolean. Then call
`summarize_exact_match_audit()` to record the sampled normalization-noise rate.
The audit is deterministic and calibration-only; it never selects hold-out
items. Its rows include reference and solver answers, so the audit sheet must
remain on the evaluator side with the protected manifest.

After the two-arm batch completes, produce the full aggregate report:

```bash
python -m alphahebe.integrations.diana.measurement.evaluation_cli \
  --dataset private/hle-measurement \
  --results private/measurement/calibration-run-1/results.jsonl \
  --output private/measurement/calibration-run-1/evaluation.json \
  --input-cost-per-million 1.25 \
  --output-cost-per-million 10.00 \
  --repeats 3
```

The evaluator refuses incomplete arms, duplicate repeats or execution IDs,
within-arm identity drift, different model/reasoning/instructions across arms, and
all hold-out or unknown sample results. The report includes valid-only and
conservative accuracy, confusion matrices and false accepts, balanced
accuracy, invalid rates/reasons, repeat agreement, answer-type/category/solver
source breakdowns, token/tool/model-call totals, estimated cost from explicitly
supplied per-million-token prices, and latency summaries. Missing usage stays
unavailable rather than being treated as zero; cost stays unavailable if any
token usage needed for it is missing. The report is
aggregate-only and contains no item IDs, trajectories, labels, rationales, or
errors.

Accuracy reports use schema `alphahebe.measurement-accuracy-report.v2` and
include item-independent judge identities. If either arm has no valid
measurements, the aggregate CLI preserves the report but exits with code 2.
Source aliases supplied to `--solver-record` must agree with any record's
declared source; requested split items without solver records are rejected.

The batch rejects request drift and a changed judge identity within one arm.
Unexpected errors stop execution and preserve completed records with a failed
state. There is no automatic retry or implicit continuation of a paid partial
run; a new run receives a new directory and distinct execution IDs. The
hold-out split is never selected by this runner.

## Diana scorer plugin

`alphahebe.integrations.diana.measurement.scorer` registers
`reference_free_measurement`. Select it through `EvaluationEnvelope.imports`.
Its `scorer_config` takes the configuration above plus `output_dir` (private
judge evidence), `arm` (`pi` or `direct`), `scope` (default `calibration`), and
optional `dataset_revision`/`answer_type` overrides when task metadata does not
provide them. Pass the key through `scorer_credential_env={"api_key":
"MEASUREMENT_API_KEY"}`. Unknown configuration fields are rejected.

This scorer actually invokes the judge on an allowlist projection of the
solver response. It does not read `task.ground_truth`. A valid verdict becomes
a Diana `ScoreResult`; an invalid judgment raises a classified scorer/provider
error with the solver response and private judgment evidence retained. Every
invocation has a unique execution ID and a solver-record digest; the scorer's
single-response interface uses sample index zero. The standalone batch accepts
explicit sample indices from the data producer.

Calibration scorer envelopes are terminal evaluation evidence only. Do not
attach them to a search collector or use their scores for checkpoint selection.
For development feedback, declare a development request and metric explicitly
and use `project_observation`. That function needs #10's actual improver
contracts; when they are absent it raises a clear dependency error. It reports
solver trajectories as unavailable until a trusted resolver is implemented.
Optional references use `solver://sha256/<digest>` and bind to the request;
arbitrary reference overrides are rejected. The projection never exports the
private judge trace or detailed provider error, and requires the result's
execution ID to match the dispatched measurement.

## Usage and runtime limits

Usage is aggregated from completed native assistant messages, with duplicate
completed events counted once. Pi 0.85.1 initializes missing usage to zero, so
an all-zero native usage record is reported as unavailable (`null`), including
when that record could have represented a reported zero. The direct control
preserves the distinction between absent usage and explicitly reported zero.
Partial or unavailable usage is never presented as a complete token total.

`low`, `medium` and `high` reasoning settings are supported by both arms. Python
calls share the remaining overall judge deadline. A verifier's code error is
returned as tool evidence; sandbox infrastructure or cleanup failures invalidate
the measurement. Timeout cleanup may extend wall time beyond the model deadline
while stopping owned processes and containers. Remote provider cancellation is
not guaranteed merely because a local worker reached its deadline.

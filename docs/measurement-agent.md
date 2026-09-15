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
Original solver record --allowlist-->   task, final answer, public trajectory
Private reference answer                attachment references + identities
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
answers and scoring data. The raw-record adapter selects allowed fields before
constructing that request. It does not sanitize arbitrary model prose: the
producer must supply only solver-visible trajectory text. A solver can discuss
an answer in its own reasoning; that is distinct from evaluator-owned gold or
scorer metadata.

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

The batch rejects request drift and a changed judge identity within one arm.
Unexpected errors stop execution and preserve completed records with a failed
state. There is no automatic retry or implicit continuation of a paid partial
run; a new run receives a new directory and distinct execution IDs. The
hold-out split is never selected by this runner.

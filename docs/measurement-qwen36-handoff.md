# Issue #41: Qwen3.6 measurement handoff

Status on 2026-10-14: **not accepted; real calibration blocked**.
This is preparation evidence, not a Qwen3.6-35B-A3B measurement report.
Historical GPT-5.6/Qwen3.5 evidence retains its original identity.

## Reviewed source and fixes

PR #13 remote head before this follow-up was
`9ef6d23138f17420e22396d87622400b9dfbb1e6`, stacked on PR #12 commit
`72cb2ff88dba0d0ed5254f5af34fb5fa51a4bd8c`.
The unchanged, clean Diana checkout is
`3bdbb66297aae036badfc2c3e272402d2ba6984b`.

- P1: protected sample metadata could disagree with the manifest's label or
  matching rule while the aggregate report still advertised that manifest's
  digest. Dataset construction/loading now rejects this disagreement.
- P1: aggregate evaluation accepted mixed judge configurations within an arm,
  despite the documented frozen-identity guarantee. It now validates every
  non-item identity field and includes the two arm identities in the aggregate.
- P2: repeated execution IDs could masquerade as independent measurements.
  Evaluation now requires nonempty, unique execution IDs across both arms.
- P2: solver task/item IDs could conflict, or a supplied problem could disagree
  with the selected task. Ingestion now rejects these contradictions rather
  than scoring an answer against the wrong task.

Regression tests cover each fix and a constructed data-CLI-to-evaluation-CLI
round trip. These tests neither call a real model nor inspect a real holdout.
This is a bounded initial review, not three clean review rounds or acceptance.

The commands and results below are historical evidence. Current provider tests
live in Diana under `tests/measurement`; Hebe retains the Observation consumer
test at `tests/integrations/diana/test_measurement_observation.py`.

## Observed local validation

Python 3.12.3; new `.venv-measurement`; editable Hebe and pinned Diana installed
with `uv pip install --config-settings editable_mode=compat` and `.[dev,diana]`,
`./alphadiana[agents]`. The initial system-cache install failed with disk-full;
retrying with `uv --cache-dir .uv-cache` succeeded.

```powershell
.venv-measurement/Scripts/python.exe -m pytest tests/integrations/diana/test_measurement_dataset.py -q
.venv-measurement/Scripts/python.exe -m pytest tests -q -rs
.venv-measurement/Scripts/python.exe -m ruff check alphahebe tests
.venv-measurement/Scripts/python.exe -m ruff format --check alphahebe tests
.venv-measurement/Scripts/python.exe examples/measurement_contract_walkthrough.py
```

- Data/evaluation tests: 17 passed, including constructed CLI generation/reporting.
- Complete measurement selection: 76 passed, 2 failed, 10 skipped.
  Failures: the 1.5-second direct worker test
  did not reach its mock server; the shebang child executable test fails with
  Windows error 193. These are not waived or described as passing.
- Full suite: collection stopped on two `fcntl` import errors in existing
  optimization integration tests; eight optional-dependency skips were reported.
- Lint and format checks passed. Contract walkthrough exited successfully but
  explicitly reported missing #10 `alphahebe.improver` Observation integration.
- No Podman/Docker command or WSL distribution is available locally. Native
  container checks, Linux runtime checks, and #9/#10 handoff remain unverified.
- Fresh editable installation is verified, not independent installed-wheel
  runtime acceptance. CI is separate and does not waive these local failures.

## Required inputs and freeze gate

@Lieyoufffff and @zongze-lee must provide or identify evaluator-private access to:

1. HLE task export at `skylenage/HLE-Verified` revision
   `0bc83643672d4f68a5f89998617a639d85e7318b`, with export/source digests.
2. Real Qwen3.6-35B-A3B OpenCode/ZeroClaw solver records, actual provider/model
   identities, weights/deployment revision, harness settings, source commits,
   run IDs and file digests. A filename or source alias is not model attestation.
3. Approved calibration and disjoint holdout item inventories; normalization
   audit decisions. The existing builder requires balanced calibration labels;
   do not silently relabel or discard examples to achieve balance.
4. Approved endpoint, API-key environment variable, immutable Podman image,
   Pi version, reasoning/token/tool limits, transport policy and current prices.
   Credentials must not be committed or posted in issue comments.
5. A Linux/rootless-Podman execution environment and PR #12 plus #9/#10 owners'
   approval of contracts, protected storage and the final holdout decision.

The current builder does not attest to a solver model or weights revision.
That provenance must be audited against actual records before freezing; the
fixes here do not make old exports into Qwen3.6 evidence. The actual Qwen provider
model identifier and protocol are not known in this workspace.

Use the commands in `measurement-agent.md`, substituting only verified input
paths and a newly frozen configuration, not historical solver results. Record
the final source commit, Diana pin, input file digests, manifest digest,
instructions digest and both judge identities alongside the private run.
After data generation, `protected-manifest.json` wraps the runner manifest;
the builder now also writes a private `runner-manifest.json` accepted by the
batch CLI's `--manifest` option. Never supply either manifest to a judge.

```bash
python -m alphadiana.measurement.data_cli \
  --tasks private/hle-tasks.jsonl \
  --solver-record opencode=private/qwen36-opencode.jsonl \
  --solver-record zeroclaw=private/qwen36-zeroclaw.jsonl \
  --calibration-ids private/calibration-ids.json \
  --holdout-ids private/holdout-ids.json \
  --dataset-revision 0bc83643672d4f68a5f89998617a639d85e7318b \
  --output private/qwen36-bundle
python -m alphadiana.measurement \
  --config private/qwen36-config.json \
  --manifest private/qwen36-bundle/runner-manifest.json \
  --requests private/qwen36-bundle/calibration-requests.jsonl \
  --api-key-env MEASUREMENT_API_KEY \
  --output private/qwen36-calibration-run-1 --repeats 3
python -m alphadiana.measurement.evaluation_cli \
  --dataset private/qwen36-bundle \
  --results private/qwen36-calibration-run-1/results.jsonl \
  --output private/qwen36-calibration-run-1/evaluation.json --repeats 3
```

These real-data commands are **not run**. Supply approved input/output token
prices to the last command only when verified; otherwise cost remains unavailable.
Report accuracy, confusion matrix (including false accepts/rejects), invalids,
repeat consistency, strata, token usage and latency from actual records only.

## Holdout and coordination

Holdout decision: **do not execute**. No final Qwen manifests or configuration
have been frozen, and no real calibration is complete. Current runners only
authorize calibration; holdout needs a separately approved terminal protocol.
Protected labels, requests, traces and item-level outcomes must not enter
optimizer feedback, checkpoint selection or public issue comments.

Next two-day deliverables, conditional on access: validate real exports/model
identities, resolve native-runtime failures, complete three clean review rounds,
audit/freeze calibration and holdout, then run three repeats per calibration arm.
Final acceptance, repeatable real evidence and consumer sign-off are outstanding.
Keep #41 open; link progress in #37 and do not move the board item to Done.
The current GitHub credential lacks `read:project`/`project` scope; the Kanban
query was rejected. A project maintainer must update the board status.

## Continuation review

The first fix commit was published after explicitly routing Git through the
same local proxy used by REST. A further review adds a directly consumable
runner manifest, UTF-8 reads, rejection of missing split-item solver records and
conflicting source aliases, cross-arm model/reasoning/instruction equality, and
exit code 2 when an arm is entirely invalid. The report schema is now v2 for
its explicit judge identities. These changes are not real model evidence.

The #37 configuration package at `8b4abd5` declares
`Qwen/Qwen3.6-35B-A3B` but supplies no endpoint or weights attestation. #11's
solver locations are explicitly historical Qwen3.5 directories, not reusable
Qwen3.6 evidence. Access blockers therefore remain unchanged.

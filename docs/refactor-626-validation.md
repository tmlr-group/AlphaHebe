# Refactor 626 validation ledger

The initial Hebe source is `e5bfc10ad66b72535bfcb5d56618d2c4e3526f9f`.
Its Diana gitlink and packaged pin both name
`64e1ff754ed98e3319ec4bf6c29b2d96bcf7753c`. The baseline does not upgrade either
pin. Checks use isolated Python 3.12.14 environments on macOS ARM64; the real Pi
SDK is 0.85.1 with pnpm 11.19.0. Heavy checks share the workspace's serialized
runner. Raw machine-local evidence is outside the repository.

## Baseline

| Check | Result | Scope and remaining coverage |
| --- | --- | --- |
| Core, OpenAI adapter and configuration search | 1381 passed, 48 skipped | Base dependencies only; skip list records optional methods, training, native providers and explicit image requirements. |
| Real Pi SDK and skills | 180 passed, 1 skipped | Real pinned SDK with a synthetic local provider. The missing-psutil source-target tests were subsequently run in the Diana check. |
| Diana integrations, source targets, pipeline and pinned trainer provenance | 846 passed, 59 skipped | Pinned clean Diana source, CPU evaluation dependencies and real macOS native checks. Skips cover optional methods, CPU training packages, explicit container images, Linux namespaces and opt-in installed-package Pi checks. |

The first sandboxed core invocation had six loopback-bind `EPERM` failures and
1375 passes. The same suite passed with host loopback access. Those failures
describe the outer tool sandbox, not a source change or a passing network test.
Missing dependencies and unavailable platform checks are not counted as passes.

## Provenance acceptance

Verified execution must bind the actual package bytes loaded by both parent
and worker. A version string, a self-declared source commit or an internally
consistent wheel RECORD is insufficient authorization. Hebe owns the accepted
Diana pin and a reviewed file-hash anchor; Core supplies package measurement and
installed-file ownership checks. The anchor is derived from a clean checkout at
the selected pin, and every wheel package member must equal a tracked Git blob.
Source and wheel layouts are recorded separately, because source-only documents
are not necessarily shipped in a wheel. Unknown or altered package files fail
verification.

Development snapshots must state their source revision, dirty state and actual
content digest. They are diagnostic evidence, not proof of a verified release
or permission to use protected promotion authority.

The first provenance implementation uses reviewed Core commit
`060c09c8547b6430feb87a2a1acc8ff16a828f3e`, installed from its explicit local
wheel. The frozen Diana anchor contains 678 tracked source files and 648 shipped
wheel files. The focused source-mode suite passed 116 tests, including forged
wheel/source maps, resource changes, pre-execution runtime drift, worker
interpreter binding, cleanup, history and protected-promotion refusal. Repository
lint and format checks passed. A clean environment containing only the three
built Alpha wheels passed isolated import/ownership verification outside the
checkout. Both a changed Diana file and a self-consistent forged RECORD were
rejected; the installation was restored and reverified. A real interpreter probe
also accepted a source invoker and the matching wheel worker. Two real installed-
wheel checks subsequently passed: protected prompt evaluation/promotion and a
separate interpreter probe. Broader integration validation remains a separate check.

## Shared immutable containers

Core commit `04438e2673f55c1675c5ddbaf7e0ca09f4dfe22d` owns the unchanged
`FrozenMapping` and `freeze_mapping` implementation. Hebe's existing internal
module re-exports those exact objects so measurement and improver consumers use
one class. The class module changes to Core; the audit found no persisted
FrozenMapping pickle or class-module consumer. JSON/wire schema identifiers,
deepcopy/asdict behavior and custom leaf semantics remain unchanged. The
consumer contract and owner-identity suite passed 146 tests without skips.

## Diana measurement ownership

Diana commit `834c0e6f45ec40810d1fc329c1bec1b2f654bd2f` owns measurement
contracts, calibration, datasets, execution, scoring and their resources. Hebe
consumes those types and retains only its development Observation projection at
`integrations/diana/measurement_observation.py`. The seven provider test modules
moved to Diana with their implementations; Hebe keeps consumer and optional-
dependency boundary tests. Existing `alphahebe.*` wire schema identifiers stay
unchanged. The submodule, packaged pin and trusted source/wheel anchor advance
together to the reviewed provider commit. The consumer suite passed 19 tests
without skips. After the atomic pin commit, 97 exact-gitlink, provenance,
worker, consumer and package-boundary tests passed on the clean commit. The measurement CLI is temporarily available from Diana pending the
shared Core UI migration.

## Shared process ownership

Core commit `4d81c4daeed073c04bd647b0792ccc2cf9cb4203` supplies private process
records, atomic persistence and exact PID/creation-time cleanup. Hebe native
execution and Pi source execution consume those mechanisms directly while
retaining their resource policies and `alphahebe.native-process.v1` wire schema.
The native public exception remains `NativeRuntimeError`; source execution
reports registry failures through its existing `PiSourceTargetError` family.
The host consumer suite passed 62 tests, including real native/SDK execution,
outer cleanup, partial startup and injected cleanup failures. One explicit
Linux constructor witness is inapplicable on macOS and remains a separate check.

## CPU training contracts

The isolated CPU environment uses the exact existing verl gitlink
`1876b06d0a3e4e71e06230be10af14492ca8a75b`, Torch 2.15.0, Transformers 4.57.6,
Ray 2.59.0 and TensorDict 0.10.0. The first run exposed missing verl imports
(91 passes, nine failures); installing the actual pinned source and its CPU
import dependencies resolved those failures without changing training code.
The rerun passed 100 tests; one converter test requires absent `megatron.bridge`.
The checks cover real tensor losses/gradients and supervision masks, dtype-
preserving native-checkpoint export, model reload, and real child-process
receipts/cancellation with explicitly mocked native training updates. Native
Megatron allocation and CUDA optimizer updates remain unverified; these checks
do not claim GPU numerical parity or benchmark quality.

## Canonical EvoX evaluation

Hebe now selects Diana's canonical EvoX benchmark, scorer and native Python
runtime. The private worker rejects registry replacement under the same key
and owns the evaluator's `native-processes` directory. Pi application source
uses a separate `source-processes` directory; each owner retains its original
record schema and the supervisor attempts both cleanups even after failure.
Preflight closes its temporary runtime. Hebe's duplicate evaluator, codec and
native Python worker/runtime are removed. All 32 native-runtime and 10 codec
test functions already exist at Diana's owner; 13 of 15 verifier tests are also
there. The immutable-envelope consumer and private registry binding remain
Hebe tests, with additional wrong-provider and caller-root refusal coverage.

The canonical-provider consumer and real Pi source suite passed 144 tests.
Four installed-wheel native pipeline cases and one Linux-only witness remain
separate checks. The next atomic pin selects Diana process-consumer commit
`b998427cf923c3d598bca462efaf02fe68e92b3e` with Core `4d81c4d`; its source/wheel
anchor is regenerated from that clean provider and frozen wheel.

The atomic pin selects that Diana process-consumer revision. A real installed-
wheel run exposed that Diana adds its public execution contract to the task
projection. Hebe now verifies trace inputs against that canonical public
projection instead of the unprojected result row. The focused regression suite
passed 65 tests; all four installed-wheel Pi/native cases then passed, including
benchmark/model switching, repeated samples, source scoring, CAS export and
sealed resume with a relocated home containing Unicode characters. The frozen
consumer commit is `7274af3ec4742d9197181038d57a6ead600ddfe8`.

## HF mechanism and training ownership

Core commit `4e9cf22b8d76dea48b9c6a5d4c79540f57c95e46` owns optional HF
model loading, generation and batching; its full suite passed 70 tests. Hebe
owns the native verl adapter, task runner and GRPO configuration. The focused
consumer/provenance/package-boundary suite passed 43 tests with the exact verl
pin and Transformers 5.10.4, which satisfies that pin's declared Transformers
range. Core's 18 HF checks also passed with this version, including an actual
local CPU model, unequal-length generation parity and chunked weight reload.
The earlier Transformers 4.57.6 checks remain historical evidence only.

The adapter tests import actual pinned verl classes and mock Ray allocation and
CUDA IPC transport explicitly. They verify rank draining, chunk limits, node
affinity, wrong-registry refusal, native TokenOutput conversion, configuration
overrides and training-pin refusal before allocation. This does not establish
CUDA execution, distributed collectives or native GPU optimization parity.

## Shared container mechanism and installed provider advance

Hebe commit `34fe54e` pins Diana `0b51cc0a` and its independently generated trusted
file map atomically. The 81 provenance/execution/observation checks passed; the
isolated three-wheel installation also rejected both a modified file and a
self-consistent forged RECORD. The Hebe wheel was checked against all packaged
Git blobs: no stale extra files or byte drift were found.

Core `7aad345` owns the bounded Docker mechanism and canonical JSON encoding.
Hebe retains only the persisted owner/schema policy and source-tree adapter;
namespace transport imports the public Core bounded-JSON helpers. All 32 prior
mechanism cases moved to Core, where 52 cases including actual Docker limits,
timeout, output overflow, memory exhaustion and cleanup passed on the frozen
commit. Hebe's focused consumer suite passed 41 cases with 9 explicit runtime
skips; the real DockerSourceRunner acceptance then passed all 9 cases, including
changed workflow/tool modules and candidate failure. Native Linux namespace
checks remain a separate platform witness and are not implied by Docker success.

## Canonical benchmark providers

Diana `c1ff9f00` now owns HLE Verified, ALE benchmark/scoring, EvoX Problems,
Circle Packing validation/scoring and their provider tests. Hebe retains public
ALE training-feedback projection and source-submission/optimization adapters.
All recipe and dynamic plugin imports now select the canonical Diana modules.
The private worker requires exact canonical registry classes after plugin
imports, rejecting same-name replacements. The source pin, Git submodule and
trusted wheel/source anchor advance together.

The final focused consumer regression passed 222 tests with no skips. An earlier
run exposed two missed consumer imports (Circle feedback validation and the
dynamically constructed plugin path); both were fixed before the passing run.
Its separate optimization subset passed all installed-provider cases but skipped
11 cases requiring the exact optional GEPA package. That package will be
provisioned for the final CPU matrix rather than treating its absence as acceptance.

## Native Apollo training ownership

The substantive native training chain from Apollo `5ff2b218` now belongs to
`alphahebe.integrations.apollo`: durable inference schemas/restore adapters,
rollout tensors/contracts, admission and retry scheduling, per-step collection,
episode rewards and invalid-action penalties, metrics, native verl trainer and
task runner. Production consumers reach Apollo only through the versioned
`alphaapollo.native_runtime` port; generic schemas come from Core. Existing
Diana sampling/training remains separate and unchanged.

The native provider has no parser. Core composes its packaged Sokoban config and
calls `training.run_native_training`, API version 1. Full composed defaults and
numeric/environment overrides match frozen original config fixtures. Persisted
`alphaapollo` wire keys and reward semantics are retained. The old Apollo class
names can forward to `NativeTaskRunner` and `NativeRayPPOTrainer` without keeping
a second training implementation.

All 123 migrated and new CPU cases passed without skips using real pinned verl,
Apollo `5ff2b218`, Core `7aad345`, Torch 2.15.0 and Transformers 5.10.4. Ten
package/import boundary tests passed separately. The initial collection run
identified missing test fixture imports and backend-test contracts outside the
initial narrow facade; tests use the existing public generation package until
Apollo adds exact aliases in its next compatible facade freeze. No production
consumer imports that old package directly. Optional unused verl engines emitted
warnings, and no CUDA/NCCL/distributed update was launched or claimed.

## P8 command ownership and public training operations

Core now owns the optimization, saved replay, model replay, pipeline, history and reference-cache parsers. Hebe retains recipe-relative path resolution, trusted replay construction, training/reference computation and durable repository operations. Legacy module commands forward to the Core app. Off-policy training exports API version 1; Megatron pretraining accepts the caller's selector callback and program-start timestamp. The moved history command tests execute in Core against a real Hebe repository.

Validation: `p8-training-domain-cli-cpu` passed 62 tests against frozen Core CLI 8a678049, including CPU reference-cache producer identity, native SFT/DPO fixture updates, Megatron provider orchestration and legacy mapping/parity commands. `p8-improvement-consumers` passed 90 recipe portability, protected replay and source-submission cases. Core's `p8-improvement-cli` passed 13 cold-help, parser and persisted history/restoration cases. GPU allocation and Megatron execution are deliberately mocked in these CPU fixture tests; no distributed/GPU witness is claimed.

## Final provider identity and legacy training names

The Diana gitlink, pin and independently verified package hash anchor now select 5c4c3967. EvoX preparation uses Diana's public `source_tree_digest` and `verify_source_checkout` exports. Native/HF old class names and the existing HF helper names are exact aliases to their canonical owners, preserving legacy module identity and override hooks.

The exact GEPA commit 0632cdb passed 427 affected optimizer/provider cases; its one initially missing Adamast case was then executed after installing Adamast 0.2.2.2. The final Diana5c anchor, worker and diagnosis selection passed 105 tests without skips. Native/HF alias and CPU adapter checks passed 25 tests. Installed Core CLI ba762403 passed four complete canonical Hydra config comparisons with numerical/AA_* overrides and eight old-name comparisons (`--config-name=...yaml` and `-cn`). The native base recipe preserves its original missing-`ppo_trainer` failure without an explicit verl search path and composes identically with that caller override. These are configuration and CPU contracts, not GPU/distributed training witnesses.

## Legacy custom training recipes

A legacy custom off-policy recipe containing only `alphaapollo.off_policy_algo: dpo` previously reached the canonical SFT default after the namespace move. The public dispatcher now normalizes only the two training keys (`off_policy_algo`, `dpo`), rejects conflicting duplicate values, and preserves caller ownership, OmegaConf interpolation, readonly/struct flags, and unrelated configuration. Old interpolation paths remain aliases to canonical values. A thin `alphaapollo_on_policy.yaml` defaults resource preserves existing custom native recipe inheritance without duplicating settings.

Fourteen CPU dispatch/configuration tests passed, including a guard that legacy DPO never calls SFT. The Apollo consumer subsequently passed all five native custom/default recipe checks; its earlier 173 algorithm/adapter/identity checks had already passed. These compatibility changes do not establish GPU training execution.

## Observed native-provider corrections

The Diana gitlink, packaged pin and reviewed package anchor advance atomically
to `2d41e330`. The provider's actual local-model diagnostics exposed cached-token
accounting, preservation of redacted partial failure evidence, and the SDK's
`max-tokens` termination vocabulary. Hebe consumes the corrected canonical
provider without changing scoring or relaxing trust. Every shipped package
member was compared against the selected clean Git revision before freezing
the anchor.

All 105 provenance, registry ownership, private-worker, diagnosis
search/promotion/resume and Adamast consumer cases passed without skips. A first
restricted-tool run passed 104 cases and could not bind the diagnosis fixture's
loopback server; the unchanged host-permission rerun passed all cases. The
checkpoint mapping module also retains its historical `_main` entry as a thin
forward to Core so old module aliases keep one owner and the same monkeypatch
surface. The earlier 5c provider wheel is an intermediate candidate, superseded
by this exact anchor.

## Durable write failures remain controller failures

The installed four-package closed-loop fault check exposed a promotion journal
write failure being converted into failed candidate evidence. The controller
then recorded an incumbent decision even though canonical successful candidate
evidence and its receipt were already durable; reconciliation correctly refused
the conflicting decision on restart.

`RunPersistenceError` now identifies only owned repository, journal and receipt
writes. Prompt and Workflow control propagate this type before recording a
terminal decision. Provider and judge `OSError` still produce failed evaluation
evidence. Existing JSON schemas and runtime scoring rules are unchanged.

The affected controller/history suite passed 331 cases; its one environment-
dependent Pi transport case was then run explicitly with the pinned 0.85.1 SDK
and bundled Node and passed. New regressions cover SQLite and filesystem writes,
actual atomic-replace failure, preserved canonical evidence, receipt recovery,
and refusal to repeat unresolved execution. The separate Apollo failure matrix
also identified the acceptance script's missing next-stage journal creation on
crash recovery; that script correction belongs to Apollo and is validated with
the combined installed packages separately.

## Final CPU matrix corrections

The complete optional CPU profile installed exact GEPA 0632cdb, SkillOpt,
TextGrad 0.1.8, Adamast 0.2.2.2, AFlow 3f457218, the Pi 0.85.1 SDK and actual
Torch/Transformers dependencies. Python 3.10 also installed the pinned verl
checkout; its declared Python range excludes 3.13, so that unsupported package
was not forced into the second environment.

The first complete source runs are retained: Python 3.10 produced 3,026 passes,
83 skips and 10 failures; Python 3.13 produced 2,871 passes, 100 skips and 19
failures. Three failures per environment were a missing Node PATH entry; the
unchanged actual HTTP/Pi proposer reruns each passed all 15 cases. Four per
environment were stale tests accepting native process execution on Darwin;
they now assert the canonical rejection while retaining actual Linux acceptance.

The real GRPO collector was missing the verified runtime identity required by
the private Diana worker. It now sends that identity and rejects a differing
returned identity before projection or optimizer updates. The actual mock-GRPO
fixture executes canonical Diana and the real CPU trainer contracts; its new
tampering case verifies no checkpoint/update/completion on an identity mismatch.
The affected Python 3.10 matrix passed 303 cases with 14 explicit native-image
or cached-model opt-ins (`final-py310-grpo-identity-and-cpu-compat`).

Pure rollout filtering, collector postprocessing and DPO numerical helpers no
longer import optional verl until they actually convert its containers or load
its preference dataset. Python 3.13 therefore retains these CPU oracles and
compares Hydra resources from the exact pinned source without importing the
unsupported trainer. The corrected selection passed 228 cases with 14 explicit
runtime prerequisites (`final-py313-pure-training-correction`). Actual private
job provenance, upstream task-runner and DataProto tests still require supported
verl; their Python 3.10 coverage is retained rather than substituting fake
provenance on 3.13. These focused corrections do not relabel the earlier full
runs as passing; final candidate reruns are recorded separately.

The API base stays independent of the command application. The `cli` extra
explicitly selects Core CLI, and `dev` includes it because command compatibility
is tested. CI now installs Core and its CLI app from the same reviewed `5017f632`
checkout, which adds Core's independently tested SDK compatibility correction.
The earlier test records retain their original dependency identities. The authoritative release combination belongs to AlphaCore's
`docs/development/compatibility.md`; Apollo's former record is a redirect. An
unpublished candidate checkout is not a claim of hosted CI success.


## Historical frozen candidate acceptance

Clean runtime candidate `e727c2f1` passed the complete Python 3.10 suite with
3,042 passes and 78 explicit skips, and Python 3.13 with 2,950 passes and 94
explicit skips. The supported source profiles, earlier failures, dependency
closure and skip accounting are recorded in the
[final Python matrix](validation/issue-626-python-matrix.md). Both source
snapshots remained unchanged throughout their runs, and both installed
dependency checks passed. These source runs use the recorded controlled Alpha
combination; they do not silently substitute the final six-wheel combination.

The earlier installed Core `f05c1dea`, CLI `6597211f`, Hebe `e727c2f1` and trusted
Diana `2d41e330` passed actual protected evaluation/promotion, interpreter
identity and fresh-process history/export/replay with no Apollo or Torch
installed (two tests). A separate independent audit passed base imports, unique
file ownership, RECORD checks and trusted Diana verification in both six-package
installation orders.

Fresh optional-profile collection exposed missing prerequisite declarations in
migrated Apollo integration tests and a source-only example import. Test-only
corrections preserve real errors from installed providers, explicitly identify
absent optional packages, and load the numerical example by its file without
adding the repository to the installed package path. The corrected profile
collected 2,783 tests without errors; its provider-independent selection passed
13 cases with 17 explicit absent-provider skips. The same corrected modules
passed all 134 cases in the supported rich CPU profile, without skips.

The [phase audit](validation/issue-626-final-phase-audit.md) recommends M2
acceptance for Hebe's P0/P4/P5/P8/P9/P10 portions and names remaining M3 gates.
Validation-only commits do not change any `alphahebe/` file or `pyproject.toml`;
the frozen runtime wheel and Diana anchor remain valid. Final release source
HEADs, exact artifacts and whole-combination rollback belong to AlphaCore's
`docs/development/compatibility.md`. No remote CI or scientific-quality result is
implied by this local engineering acceptance.

## Historical V2 installed acceptance

The V2 installed combination was Core `5017f632`, CLI `6597211f`, GUI
`678b8894`, Apollo `708854d7`, Diana `2d41e330` and Hebe `e727c2f1`. It passed
51 independent installation/identity commands in 18.731 seconds, including both
opposite orders and trusted Diana verification. The six frozen Diana/Apollo
adapter cases passed in each order: 12 executions without skips. These adapter
providers are constructed fixtures rather than live-model quality evidence.
The report is `.refactor/evidence/final-six-wheel-audit-v2-host/README.md`.

The independent Hebe environment upgraded only Core and kept every distribution
version unchanged, with no Apollo or Torch installed. Its actual protected
promotion/evaluation, private interpreter and fresh history/export/replay pair
passed again: two tests without skips, 8.65 seconds for tests and 10.701 seconds
for the complete wrapper. Evidence is
`.refactor/evidence/hebe/20261103T224020777297Z-v2-installed-protected-promotion`
and `.refactor/evidence/hebe-protected-v2/README.md`.

The actual installed Core GUI/Apollo control and conversation journeys passed
in 64.356 seconds with cached Qwen3-4B, Chrome 156, Node 24 and 16 model calls.
Stop followed visible partial output; Deny prevented a proposed edit; separate
Allow decisions performed the scoped edit and immutable registered test. Exact
parent/branch history and a distinct second workspace were verified. Restart
retained queued input and an unsent draft without new calls or trajectory changes.
All journeys passed first attempt, with unchanged prompts/budgets, external
acceptance oracles and no reroll, fallback provider or product edit. Every
directly owned process exited zero and was reaped. Backend inference and the
trusted test's descendant-cleanup receipt remain unknown: this does not prove
server-side GPU cancellation or strong OS isolation. Branches share workspace
files, and the full-page laptop screenshot's stitching repetition is recorded.
The inspected desktop/fixed narrow captures and exact runtime versus older
test-input identities are documented in
`.refactor/evidence/hebe-gui/real-control-conversations-708854d7/README.md`.

The V2 installed HTTP/durable/fault matrix passed all 17 cases in 55.305 seconds
(`apollo-loop/20261103T223325085946Z-v2-six-wheel-fault-promotion`). Its separate
real Qwen3-4B wrapper passed in 36.399 seconds with 11 initial calls, zero resume
calls and 3,499 known tokens. Both holdout scores were zero; the retained
incumbent was explicitly reloaded and executed, still answering incorrectly.
The owned server exited zero. Evidence is
`.refactor/evidence/apollo-loop/real-local-708854d7-final/evidence-summary.json`.
This is engineering acceptance, not demonstrated improvement in model quality.

The original full CPU profiles and earlier installed runs above remain unchanged
historical evidence. These documentation updates change neither Hebe's frozen
runtime nor its Diana source pin/anchor. Publication, verified server policies
and post-merge checks remain distinct delivery work; Hebe has not adopted
Apollo's human-review requirement. Native/GPU/scientific M3 exceptions remain
explicit in the phase audit.

## V3 review correction acceptance

Substantive review found and corrected direct DPO legacy-namespace handling and
lazy relative OmegaConf scope. The final runtime is `9a4b6e47`; Diana's exact
2d41 pin/anchor is unchanged. Clean complete source runs passed 3,070 cases on
Python 3.10 and 2,972 on Python 3.13, with 78 and 94 explicit skips respectively.
The installed V3 combination passed both installation orders, protected
consumers and the actual supported learning/DPO contracts. See the
[review correction acceptance](validation/issue-626-review-correction-acceptance.md)
for exact commits, wheel identity, measured environments, failed mixed-profile
diagnosis and remaining M3 conditions. Earlier full-suite and post-main passes
are retained as historical scope; they did not detect the direct-DPO defect.

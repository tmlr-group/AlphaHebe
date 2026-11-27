# Issue 69 baseline and execution ledger

Current execution results: [Linux acceptance checkpoint, 2026-11-05](../validation/refactor/server-acceptance-20261105.md).

This is the implementation ledger for [Hebe #69](https://example.invalid/private-reference).
The [shared coordination register](https://example.invalid/private-reference)
owns cross-repository ordering and offline candidate qualification. The initial
[contracts](../architecture/issue-69-contracts.md) distinguish existing behavior
from the work still required. No stage is complete merely because this ledger exists.

## Frozen source and package baseline

The isolated implementation branch starts at
`73004115955d4d0a4f2658f9645e46715564100f`. The original checkout is not an execution
dependency; its preserved, untracked `alphadiana/` directory is neither removed nor
imported. Only the external `third_party/verl` gitlink remains part of the project.
The shared development bundle remains pinned to
`5a7bf834463a7199ec4219a0bcae116c4c1101a6`. Hebe has not adopted Apollo's governance
policy; local `AGENTS.md` supplies the validation rules.

| Input | Frozen identity |
| --- | --- |
| Core main inspected | `b39f0292ee856bc3b6271a20bd077606386066cc` |
| Apollo main inspected | `2ceca8e2ce64db943518c937cc22ac49afd6cc4f` |
| Diana main inspected | `5f3ff1f55ece2e3dbe7d0118d8781bf63a129f8b` |
| Hebe runtime Git tree | `cb853f09e4fcda7f05e76f09c3e059698e90133d` |
| Hebe tests Git tree | `8f3537f232d38b4b61f9535957b6781fa610ac94` (225 tracked test-area files) |
| Approved combination | `626-training-cleanup`, manifest SHA-256 `a67fcf52841dfbb8152ad0b5e12c8624c418275676133bce5c81de7fae812696` |
| Diana runtime pin | `2c42d73e506dcd10337fcf8c4ce90658f27c4720` |
| Diana trusted anchor SHA-256 | `e81bebc148f9e8e20e27959370591814d685450daa7ff0ef911041c30a627ed7` |
| verl source pin | `1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| Pi SDK / lock | `@earendil-works/pi-coding-agent` 0.85.1; lock SHA-256 `de3c2e759f55252b98986f4dadb25378ee001fb8a3a6839160a3fe3446a21ec7` |

The runtime and test trees equal the earlier full-suite candidate
`5767a78731283504f1c182db94b3b17610f35600`; later publisher/tooling changes are not
relabelled as having run in that suite. Historical results were 3.10: 3025 passed,
162 skipped; 3.13: 2922 passed, 180 skipped. Separate optional-profile checks
passed 84 and 86 respectively. These are historical profile results, not a new
issue-69 full baseline or native acceptance. Preserve the previous exact wheels,
compatible state snapshots and the original failure/skip records for rollback.

## Observed local checks

On 2026-11-04, the clean baseline above passed **193 tests, zero skips** in the
existing read-only Python 3.13 dependency profile. The check asserted that Hebe
loaded from the isolated source tree and disabled bytecode and pytest cache writes.
It covered the following exact selection:

```sh
python -B -m pytest -q -ra -p no:cacheprovider \
  tests/unit/runs/test_repository.py \
  tests/contracts/workflows/improvement/test_contracts.py \
  tests/unit/workflows/improvement/test_dispatch_recovery.py \
  tests/unit/search/model/test_sampling.py \
  tests/integration/verl/test_owned_provenance.py
```

The actual wrapper also asserted the import origin before calling `pytest.main`.
Its source fingerprint was
`e8e51cbdd26d1eee09fa1bb09910c982ce7a2ea6586d8fbf9b1a1555b2732dae` and remained unchanged.
The retained task receipt is `hebe-69/20261104T102448732611Z-s1-pure-contract-baseline`
(receipt SHA-256 `bbc67bfed8deff41fce227db009ffde6fbb8c87b30200d679d537c5d3ad92f4f`).
This proves repository, campaign, sampling and constructed source-admission
contracts only; it does not execute a trainer, real model, capture producer or service.

## Reproducible validation matrix

Fresh task environments must reproduce the ordinary dependency versions/sources
of the approved 3.10 and 3.13 profiles, install exact provider wheels, and bind
editable Hebe only to this worktree. Inspect distributions, import origins,
RECORDs, provider bytes and Diana trust before and after a run. Preserve historical
environments. Installed-wheel acceptance uses a separate fresh environment outside
all source trees; editable source tests do not substitute for it.

| Check | Command or scope | Scheduling / present status |
| --- | --- | --- |
| Full source baseline, each Python | `python -m pytest tests -q -ra -p no:cacheprovider --junitxml <new-output>/full.xml` | Frozen `1e2bb45` passed: 3.10 3025/162 skips; 3.13 2922/180 skips; later implementation is outside this baseline |
| Static | `ruff check alphahebe tests examples scripts`; `ruff format --check alphahebe tests examples scripts` | Bounded; run on each frozen implementation slice |
| Optional Pi/AFlow/resource delta | Existing `tests/integration/pi`, skills and official-AFlow cases with exact SDK/Node/checkout inputs; two YAML comparison cases on 3.13 | Separate named profile, not silently folded into full results |
| Base independence | Exact Core + Hebe wheels, selected ordinary dependencies, blocked Apollo/Diana imports in actual worker | Required before standalone claims |
| Public training admission | Owned provenance, direct SFT/DPO entries, config-only imports and Core forwarding contracts | CPU contract proof; GPU backend still pending |
| Numeric local | Profile in the contracts document; actual local Pi tool protocol and objective execution | Bounded tool-protocol preflight passed; fixed/adaptive optimization acceptance remains pending |
| Linux/NVIDIA | Tiny standalone SFT, then affected algorithms/native/distributed matrix | S10 only; no server/GPU execution in the Mac stages |

For offline artifact-consumer tests set `ALPHAHEBE_TEST_ARTIFACT_BUNDLE` to the
verified approved bundle. Optional Pi/AFlow variables must name the measured
inputs explicitly; leave unrequested native/paid opt-ins disabled. Inspect every
skip and distinguish unsupported platform, missing optional dependency and
unexecuted opt-in. No blanket exclusion of migrated training tests is permitted.

## Migration and consumer inventory

| Current owner | Required destination / boundary | Acceptance before removing old use |
| --- | --- | --- |
| `improver/tools.py`, `fixtures.py` | Real durable job adapter over `runs/`; campaign accounting stays campaign-owned | Restart/concurrent/ambiguous dispatch with actual fixed execution; fixture outcomes are insufficient |
| `integrations/diana/provenance.py` | Generic Hebe/Core identity in a provider-neutral owner; Diana verification stays optional | Preserve measured executable resources and historical Diana shape; backend admission without unrelated evaluation metadata |
| `integrations/verl`, `integrations/megatron` | Training semantics in `model_opt_methods`, execution in selected `backends` | Existing losses/config/source admission/export contracts and actual affected platform checks |
| `pipeline`, `improver` | Fixed/adaptive `workflows` sharing the same job owner | No duplicated execution or budget state; unsupported continuation still refused |
| `integrations/diana` | Evaluation/capture consumer, explicit provider identity | Public capture producer before consumer switch; protected projection and training batch policy remain distinct |
| `integrations/apollo/runtime.py` | Sole Apollo native API import boundary | Preserve v1, injected-resource ownership and native episode behavior |
| Core CLI training/config/converter imports | Coordinated public client migration | Installed old/new entry/config checks before any used facade disappears |
| Apollo learning forwarders | Coordinated canonical Hebe owners | Exact object/public export identity and algorithm consumer checks |
| Examples/configs/tests/docs | Target issue-69 layout, moved with their callers/resources | Discovery, installed resources and representative entry points; no empty organizational packages |

## Stage ledger

| Stage | Status | Next exit evidence |
| --- | --- | --- |
| S1 baseline/inventory | Active | Fresh full profiles and remaining consumer/profile inventory |
| S2 contracts/profiles | Active | Agreed contracts, executable failure fixtures and measured local prerequisites |
| S3 shared mechanisms/identity | Active | Provider-neutral identity focused checks passed; needed Core contracts and installed consumers remain |
| S4 methods/backends/real job adapter | Active | Durable job records focused checks passed; actual fixed child adapter and local execution remain |
| S5 fixed/adaptive workflows | Planned | Real runtime chooses from actual adapter evidence |
| S6 optional integrations | Planned | Producer-first capture/native handoff and declared platform evidence |
| S7 service/application callers | Planned | Thin facade over existing authoritative job records |
| S8 whole-repository packaging | Planned | Mapped tree, installed resources, navigation and consumer compatibility |
| S9 Mac acceptance | Planned | Full applicable checks and actual selected local profile |
| S10 Linux/NVIDIA/final combination | Planned | Changed weights, fresh reload and remaining required native/distributed evidence |

Issue closure requires every accepted exit. Mac completion, server handoff readiness
and completed server acceptance are separate states. Hosted registry/access remains
deferred under the offline delivery decision, without changing CI or inventing a pass.

## First provider-neutral identity slice

`runs.provenance` now owns the unchanged executable-resource hashing algorithm
and the Hebe/Core/PyYAML implementation identity. Native training reads that
identity directly; it no longer imports Diana's integration or queries evaluation
dependency metadata. Diana's existing public helper adds its original five
dependency versions to the generic measurement. Its trusted package verification,
pin, anchor and worker checks are unchanged.

Focused source checks passed 26 cases on Python 3.13 and 50 on Python 3.10
(the latter includes native training admission fixtures). Ruff and format checks
passed on all five changed Python files. A separate read-only review found no
blocking issue. The cold subprocess regression rejects optional-provider imports
and optional metadata queries; resource-mutation and direct-entry admission cases
remain active. These are source contract checks, not installed-worker or GPU proof.

Retained runner receipts are `hebe-69/20261104T104346162976Z-neutral-provenance-py313`
and `hebe-69/20261104T104407018291Z-neutral-provenance-py310`; both bind unchanged
source fingerprint `87d1a6e104ba3ed9a40d8f5cc4c84cf238754e77947d85348fa6aa9e99791b0c`.
The new code produces a new implementation binding. Existing records are not
rewritten, and this change does not authorize continuation across a historical
identity mismatch. Fresh full S1 runs use a separate frozen checkout at
`1e2bb45a91bfbd07487a6e96f3420d4736b2589f`, so subsequent implementation cannot
change their source midway through execution.

## Durable job storage foundation

`JobRecord` and `JobReservation` now belong to `runs`, alongside additive
`alphahebe.job.v1` metadata in the existing `RunRepository` SQLite database.
Reservation, dispatch-owner recording, cancellation intent, uncertainty and one
terminal receipt share its transaction/event authority. Existing run/artifact
rows are preserved. There is no import from `runs` into `improver`, no second
status database and no whole job represented as a `TrialExecution`.

Only the caller that receives a newly created reservation may attempt its initial
dispatch. Reopening a pending or uncertain record never creates another permit.
The API is cooperative local authority, not an authentication capability: the
execution adapter must verify its owned child and validate controller receipts.
A terminal record requires an explicit receipt and confirmed owned cleanup;
neither a cancellation request nor an available lease supplies that confirmation.

All run-repository tests passed on Python 3.13 (142 cases), and the same tests plus
the existing campaign dispatch/recovery file passed on Python 3.10 (157 cases).
The new fixtures exercise concurrent independent SQLite connections, old-table
migration, request/owner/implementation conflicts, failed reservation/receipt
transactions, immutable completion on restart and cold import boundaries.
Ruff and format passed; a separate read-only review found no blocking issue.
These fixtures do not execute the planned real subprocess adapter or model.

Retained runner receipts are `hebe-69/20261104T105104745679Z-durable-job-records-py313`
and `hebe-69/20261104T105148150833Z-durable-job-records-py310`, both with unchanged
source fingerprint `0e95341b9d6e9a981c80cb668ff64067fd88d82331d404cf0a1baba2c2782571`.
The worker dispatch, actual controller result projection, cancellation of nested
processes and crash/reconciliation witnesses remain required before S4/S5 exit.

## Provider-neutral configuration artifacts

`artifacts.configuration` and `artifacts.structured` now own generic named
configuration serialization, allowlisted mutation and repository lineage. The
numeric example uses this owner directly. The Diana adapter specializes the
generic implementation while retaining `alphadiana.agent-config.v1`, its typed
`ExperimentConfig` projection, native model/runtime guard and original proposal
instructions. New standalone payloads use `alphahebe.configuration.v1`; neither
codec silently accepts or relabels the other's historical payloads. The documented
`integrations.structured` import remains an exact-object export of the canonical
owner, including lookup of a trusted pickle produced by the frozen baseline.
Internal callers use the new owner; there is no second implementation.

Focused checks passed **109 tests and seven explicitly unexecuted Podman/native
opt-ins on each Python version**. The cold numeric subprocess blocks Diana,
Apollo and trainer imports and executes the actual objective at the initial
configuration. It is not an installed-package absence test or a model-driven
optimization. The first run retained one stale test assertion expecting the
Diana codec after its test consumer moved to the neutral owner; the corrected
expectation and distinct-identity regression passed. Ruff and format passed on
all 542 Python files. An initial static launcher could not find `ruff` on PATH;
the recorded retry used the task interpreter's explicit module, without changing
dependencies.

Final source receipts are `hebe-69/20261104T112504834662Z-neutral-configuration-compat-py313`,
`hebe-69/20261104T112652743216Z-neutral-configuration-compat-py310` and
`hebe-69/20261104T112734804255Z-neutral-configuration-compat-static`, with unchanged
fingerprint `922f66a1b3ddeb857d11d95775db96c2fa8ab948132a41124c1239d232de354f`.

## Actual baseline and local-model prerequisite

The separate frozen `1e2bb45` source completed both fresh full profiles:
Python 3.10 **3025 passed / 162 skipped** and Python 3.13 **2922 passed / 180 skipped**.
The differing optional inventories, complete JUnit records and provider/original
environment equality are retained in `hebe-69/baseline/hebe-full-310/report.json`
and `hebe-69/baseline/hebe-full-313/report.json`. These runs do not cover the later
provenance, job-record or configuration implementation slices.

The local tool-protocol prerequisite passed in 2.489 seconds at
`hebe-69/numeric-tool-preflight-host-4/report.json`: the pinned model actually
called `measure_numeric(x=2)` and consumed its returned objective. Its owned
server exited. This uses the declared model/server hashes, Pi 0.85.1 and measured
Node 24.22.1, temperature zero, top-p one, seed zero, at most three requests,
128 output tokens per request, 30 seconds per request and 120 seconds per session.
The server and Pi both declare an 8192-token context. It proves this small tool
protocol only, not standalone installed execution, search quality or adaptive
workflow completion.

All earlier attempts remain evidence: host-1 refused an incorrectly transcribed
model hash before launch; host-2 refused the SDK's `max_completion_tokens` payload
at the task gate before generation; host-3 generated one token and stopped at
length. The pinned SDK reserves 4096 context tokens, so the original 4096-context
profile left one output token regardless of an explicit 128-token option. An
actual model-runtime/SDK serializer witness intercepted four requests before
transport: both 4096 cases serialized one token and both 8192 cases serialized
128, with zero fetch calls. The new profile changed both context declarations;
it did not override the SDK safety clamp or loosen any completion predicate.
That diagnosis is `hebe-69/numeric-context-budget-offline/report.json`.

## Real fixed numeric job lifecycle

`workflows.jobs.NumericJobs` now reserves the existing canonical job record before
launching its one bounded execution. It binds a local-only Pi configuration and
the canonical `workflows.numeric` factories. A detached supervisor owns a live
process-group guardian and the existing fixed pipeline. Loss of either owner pipe
stops that owned group; no persisted PID grants cancellation authority. Explicit
cancellation is durable intent consumed by the original supervisor. The model
endpoint is external to this group and is not claimed as cleaned by the job.

`status` reads durable dispatch state; `running` is not a live-process assertion.
`reconcile` records missing ownership/receipt as uncertain and never dispatches.
A completed result requires original phase, configuration, selected artifact,
search journal, independent repeat journal and execution receipt bytes. Its
result reader verifies those hashes without invoking a method or model. Neither
exit zero nor an available lease supplies success or cleanup evidence.

Seventeen cases passed on **both Python 3.13 and Python 3.10** in fresh Core/Hebe
source-development profiles without Apollo, Diana or Torch. They execute actual
subprocess pipelines with an explicitly bound scripted optimizer: measured numeric
trials, concurrent single dispatch, duplicate/reopen reads, cancellation and timeout
of a nested child, supervisor death, submission-process exit, terminal receipt
write failure, immediate postcommit crash and changed output refusal. These are
execution and recovery contracts, not model-driven optimization acceptance.

Final receipts are `hebe-69/20261104T114936357638Z-numeric-job-process-host-second-py313`
(7.849 seconds), `hebe-69/20261104T115113010024Z-numeric-job-process-host-py310`
(7.635 seconds) and `hebe-69/20261104T115256803032Z-numeric-job-static-final`.
All bind unchanged source fingerprint
`5c8e1ed7534f8dd28d0f56f297e83d917fc0043ec7c73c534b61ff1facb4edaa`.
Ruff and format checks passed on all 567 Python files. The new Core dependency
profile uses the reviewed lifecycle candidate wheel with SHA-256
`04322ce561eed715e8c6a88055c83a6ab8f17babbb1cd36ef000dbf2533bf8e8`;
the previously accepted environments were not changed.

Earlier attempts remain separate: initial fixtures omitted explicit Pi credential
configuration and the parent run record; a restricted-agent run could not inspect
processes or execute Core's Darwin cleanup verification; the first host attempt
passed twelve cases and rejected a scripted optimizer that omitted its final
controller termination tool. The corrected fixture acknowledges that transition.
The first Python 3.10 profile preparation omitted pytest's two Python-version
dependencies and failed `pip check` before tests; a separate fresh profile includes
their exact approved pins. None of those attempts is counted as acceptance.

The generic `ImprovementJobStore` projection, original artifact publication and
loaded-version measurement linkage remain the next adapter work. Fixed/adaptive
actual-model execution, fresh installed-worker acceptance and later native/GPU
rows are still required for the issue's S4–S10 exits. This lifecycle slice does
not authorize generic trainer continuation or complete the issue.

## Numeric publication and campaign job projection

The numeric capability now implements `ImprovementJobStore` over the existing
`NumericJobs` records. Admission binds the canonical parent payload, the explicit
numeric method, strict minimization, parent evidence references and a budget for
one optimizer session plus at most nine target measurements. Invalid or missing
parents and insufficient budgets refuse before reservation or worker dispatch.

The original owned worker publishes the selected configuration into the campaign
repository, reloads both parent and selected versions, and measures them through
the numeric executor. Publication and each measurement have separate durable
intent/result journal entries. A failure in the second measurement retains the
first measurement and a pending second dispatch; reopening refuses re-execution.
The status projection verifies original receipt bytes and canonical artifacts.
A successful process without those receipts cannot become a measured improvement.
The objective is the declared ordinary numeric example, not protected evaluation.

The measured receipt accounts the search executions, independent repeat and two
loaded-version measurements. It records zero target model/tool usage because this
numeric target is pure computation; optimizer token usage remains in the original
session record. Missing owner acknowledgement stays uncertain without taking a
lease that a starting original supervisor still needs. The original dispatch can
subsequently finish that reservation; no new dispatch authority is created.

All **28 cases passed with zero skips on both Python 3.13 and Python 3.10** in the
same isolated development profiles. This includes an actual subprocess pipeline
whose selected version is published, loaded and measured; duplicate status/submit
never invokes the optimizer again, and missing measurement files refuse. The new
pure boundary cases also retain partial evidence after failure and reject a wrong
selection digest or nonnumeric mutation before publication. Receipts are
`hebe-69/20261104T121404720620Z-numeric-projection-host-py313` and
`hebe-69/20261104T121405878146Z-numeric-projection-host-py310`, binding fingerprint
`23a8ac149d3c6293f31938cb2fed07708f7c4cb9337781a89db0fd6a2a440371`.
The earlier pure selection passed 18 cases with 10 process cases deselected; its
preceding attempt retained one test expectation error for `UnknownRecordError`.

This closes the concrete numeric job-store projection, not a model-driven adaptive
campaign or a training capability. Fresh installed fixed/adaptive execution and
the remaining S4–S10 requirements remain open; no continuation of an interrupted
optimizer or arbitrary trainer cleanup is claimed.

## Text-method ownership

Concrete GEPA/ComBEE, TextGrad, SkillOpt, AFlow and MetaHarness implementations
now live in `text_opt_methods`. The artifact-to-text OptimizeAnything frontend
lives in `workflows.optimize_anything`; generic search contracts do not import
concrete methods. Internal imports and registry loaders use those canonical owners.
Supported historical method leaves forward to the same module objects, and their
package exports retain the same classes/functions. They contain no second algorithm
implementation. Historical class deserialization and monkeypatch targets are covered.

The 25 relocated implementation modules have equal non-import ASTs and import
multisets after only qualified-owner substitutions; formatting/import order is
not claimed byte-identical. The retained static proof is
`hebe-69/text-method-relocation-static.json`, SHA-256
`d82844a5ff6aa9eb215d5afccf34a08a96c0f62198ad3f856ae683706675b4ef`.
The new canonical method package deliberately does not export the workflow frontend.

A fresh Python 3.13 profile preserves the baseline's ordinary versions/sources and
provider wheels, replacing only Core with reviewed `2c6e5216` wheel SHA-256
`bf6bbfc4665a7ab9c985b73f35b6bd43f3e6cfbc85b755c03297553db7fcea0a`.
The original environment was unchanged. The affected method/consumer host selection
passed **284 tests with 34 explicit skips** in 83.89 seconds, including actual
pinned GEPA, SkillOpt, TextGrad and AFlow contracts. Receipt
`hebe-69/20261104T124243034475Z-text-methods-host` binds unchanged fingerprint
`9eb5a7b5c846376ba7af79f5d803bdf5368f7b4a6b7b7da1080fc6f22a749df0`.
The skips are 26 optional Bubblewrap/Codex/Qwen cases and eight native Diana image
cases. This is not actual model or native-platform acceptance.

Earlier attempts remain retained: one collection error used the method registry
namespace for the relocated workflow frontend; the next restricted-agent run passed
255 cases but encountered socket permissions, an absent Node PATH, a downstream
zero-call assertion and one old test-helper import rewritten too broadly. The two
test import mistakes were corrected, and the final host selection above exercised
the affected source without those environment restrictions. No algorithm behavior
was changed to accommodate those failures. Full final-combination acceptance and
model-training backend relocation remain separate S4–S10 work.

### Standalone Pi decision transport

`integrations.improver_pi.PiSdkRuntime` now binds one fresh local SDK session to
exactly the existing six improver tools. The tool backend retains admission,
measurement, budget, cancellation and incumbent authority. A FileLease and
SearchJournal precede model dispatch; reopening the same journal refuses a new
session after either success or failure. This is inspection/reconciliation
support, not optimizer continuation. Status waiting polls the same job and is
bounded by the original turn deadline. Tool/event persistence failures remain
fatal even when an SDK converts a handler exception to model-visible feedback.

The final focused Python 3.10 and 3.13 checks each passed 38 cases, with the
unaffected HTTP transport case explicitly deselected. The evidence wrappers are
`20261104T130455634226Z-standalone-pi-improver-transport-final313` and
`20261104T130512618287Z-standalone-pi-improver-transport-final310` under the local
Hebe #69 evidence ledger. Two earlier attempts failed because the new test
fixture omitted required Pi configuration fields; those attempts are retained.
Independent review accepted the exact three source/test files. These tests use
an explicit session fixture; they do not establish real model competence or
complete adaptive campaign acceptance. The original Podman binding remains
available and unchanged.

### Standalone numeric campaign composition

`workflows.campaign.run_numeric_campaign` composes the existing job store,
measurement projection, improver tools and Pi decision transport. It measures the
loaded parent once and debits one target-measurement unit before the decision
session. Only the backend's measured promotion can change the observation's
version; the resulting observation verifies the original owned publication
receipt. A per-run lease and fresh output directory precede dispatch. Existing
output supports inspection, not a fresh optimizer session or automatic retry.
Cleanup requests cancellation for every admitted live job before waiting, retains
unreadable/uncertain records, and cannot infer cleanup from releasing the lease.

The final Python 3.13 host gate passed **7 tests, zero skips**, in 1.27 seconds
(wrapper 1.49 seconds), receipt
`hebe-69/20261104T131924992174Z-numeric-campaign-composition-host313-final`,
source fingerprint `2e81000895560c5e378b71bb573374adc958f31bc75a311e9a18c455ee2c6e0e`.
The actual worker case uses explicitly constructed decision and optimizer
sessions: it executes the real pipeline, publishes and measures the selected
version, and returns that measurement to the next decision action. The first
host attempt retained six passes and one fixture failure: a successful submit
includes `error: null`, while the fixture incorrectly required the key to be
absent. Its admitted worker was cancelled and cleanup confirmed; only the test
expectation changed. Independent review accepted the final two-file slice.

This establishes composition and process contracts. It does not establish that a
real model can finish the fixed search or choose an adaptive action. Those local
profile gates and the remaining structural/provider/GPU stages remain open.

### Repair-observation availability after the local fixed-profile failures

The installed numeric candidate's original 0.5B attempt stopped after two model
requests without entering a complete iteration. The explicitly selected 4B
profile later made 21 requests and measured the draft, but asked seven times for
`candidate-0001` repair observation zero after declaring no repair checks. The
controller correctly refused its unfinished revision chain. The measured draft
was not published as a successful improvement. Both attempts retain their
original request/response evidence, unchanged package/runtime identities and
confirmed owned cleanup; neither is a passing fixed-job acceptance result.

Repair feedback now states `repair_observation_count` for the existing authorized
retained observations. Zero-count reads refuse with a specific explanation and
refer to the unchanged revision gate. The diagnosis skill explains that
`sequential-repair` can require another measured revision even when there are no
repair observations. The evidence filter, checks, scoring, admission, budgets
and required revision count are unchanged. Checks cannot be declared after the
proposal, and no new evidence becomes readable. The changed packaged skill hash
continues to participate in the existing workflow recovery identity.

The old implementation failed all four strengthened numeric-chain cases on the
missing availability field. The repaired affected selection passed **187 tests,
zero skips, on both Python 3.10 and 3.13**. It preserves the original six
measurements/two revisions, rejects late checks without another execution, checks
positive authorized observations, and retains historical replay assertions.
Receipts under `hebe-69` are `20261104T132209958389Z-repair-feedback-old-runtime-negative`,
`20261104T132255714044Z-repair-feedback-focused313`, and
`20261104T132341585027Z-repair-feedback-focused310`. The latter uses read-only
baseline dependencies with the current source origin explicitly asserted; it is
not an installed-wheel check. Both positive runs bind source fingerprint
`9dc2d736b7327517883964a197e03e727195087c5ed5a1f568a1d27306d349fe`.
Ruff check and format validation passed for all 583 Python files. Independent
review accepted the five changed source/test/skill files. Fresh installed
acceptance and one explicitly admitted revised local model profile remain pending;
this feedback correction alone makes no model-competence claim.


### DPO method and verl backend ownership

The offline preference objective and reference-data contract now live in
`model_opt_methods.dpo`. Native loss adaptation, dataset/collation, trainer
allocation, namespace normalization and pinned-source admission live in
`backends.verl`. The four supported historical `integrations.verl` leaves resolve
to the exact canonical module objects; historical class/function pickle lookup
continues to resolve. The cold package/dispatch/provenance imports do not import
Torch, verl, Ray, Diana or Apollo. Selecting the tensor objective requires Torch
but does not import or allocate verl. No objective, reference-cache schema,
validation order, distributed lifecycle or source-admission rule changes.

All original top-level functions/classes in the four split modules have exactly
one equal AST implementation after qualified import-owner substitution. The
static receipt is `hebe-69/dpo-owner-parity.json`, SHA-256
`f3e34247e5d0be93dcf5204d537b3d307651f55f86c2eaa6f7f50ad8178e39ca`.
The verl pin moved to packaged `backends.verl/pin.json` with identical bytes.
The existing `integrations.verl.configs` resource package is retained deliberately;
its DPO custom dataset selector now names the canonical backend. Code must use
that resource package rather than guessing a config directory beside the moved
Python module.

The Python 3.10 profile with the actual pinned verl dependencies passed **149
cases, zero skips**, in 12.40 seconds. Its existing dependencies were read-only,
and the current Hebe source origin was explicitly asserted. This is source CPU
validation, not an installed-wheel or CUDA-update claim. The first run retained
148 passes and one test-fixture error: it guessed config resources beside the
old module path. The corrected fixture uses the supported Hydra package resource.
The final Python 3.13 profile passed **107 cases with eight explicit skips** in
21.63 seconds. That environment has Torch but not the pinned verl package/config;
its skips cover dataset/pair batching, the mocked native runtime, two ownership
cases, native composition and two exact config comparisons. The corresponding
3.10 selection covers the native dataset, mock-runtime and ownership contracts;
the exact two configuration comparisons passed separately on Python 3.10 in
2.91 seconds against the final resource-reader bytes, receipt
`hebe-69/20261104T134205618439Z-dpo-final-resource-config310`.

Final receipts are `hebe-69/20261104T133358798677Z-dpo-ownership-cpu310-final`
(fingerprint `7652b66e2fbf4363cbb1e5d1f0651c778f7f187e69b9957112fbf91eff549e08`)
and `hebe-69/20261104T133516733608Z-dpo-ownership-cpu313`
(fingerprint `e7b581de48c71df3ab80553d39322e7f2cd4dd0b9a353ab49b14bbe2f4953f6a`).
The latter includes the final resource-reader correction and import ordering.
Final full-profile and installed-wheel resource checks remain required; native
GPU weight updates and checkpoint reload remain S10 work.

The immediate Core CLI contract is unchanged except for the new canonical
import: `alphahebe.backends.verl.off_policy`,
`OFF_POLICY_TRAINING_API_VERSION == 1`, `main_entry(config)`. Both old and new
module commands forward to Core's CLI. Hydra still uses
`pkg://alphahebe.backends.verl.configs`; no consumer should infer resources
from `off_policy.__file__`. Other HF/SFT/GRPO and Megatron callers remain supported
at their existing paths until their separately reviewed ownership slices and the
versioned improvement-service client migration. This slice does not claim that
all training backends or the S4–S10 issue exits are complete.

An initial static wrapper invocation contained an invalid placeholder command and
failed before running a checker (`20261104T134137988280Z-dpo-ownership-final-static`).
It is retained as a preparation error and is not validation evidence.
The corrected static receipt `20261104T134244935490Z-dpo-ownership-final-static-v2`
passed Ruff check, format validation for 594 Python files, whitespace validation
and the unchanged function/class ownership proof.


### Megatron execution ownership

The pretraining framework adapters, component registries, architectures, tokenizers,
datasets, native forward components and checkpoint converters now live in
`backends.megatron`. All 38 original Python modules have equal complete ASTs after
only the qualified owner-prefix substitution, including the masked-diffusion
math and constructor/dispatch order. Framework-specific forward hooks remain
backend extensions; this relocation does not claim a new trainer or algorithm.
The static receipt is `hebe-69/megatron-owner-parity.json`, SHA-256
`c250761e253f3a05b47634885c2ae365fda7dedd4fc80435b8273cc2067dd12e`.

Historical leaf imports return the canonical module object. Historical package
exports delegate to canonical objects but retain their own package paths, so old
and new child imports cannot create a second registry or duplicate factories.
Both import orders, old pickle references and custom selector paths are covered.
The historical commands still delegate parsing to Core CLI. The canonical
pretraining API is `alphahebe.backends.megatron.main_pretrain`, version 1,
`main_entry(*, extra_args_provider, program_start_time=None)`; selectors and
Megatron's parser behavior are unchanged. Conversion remains explicit through
`alphahebe.backends.megatron.converters.get_converter(name).export(...)`.

The canonical backend owns the HF modeling implementation copied into exported
checkpoints. Its resource path and package-data entry moved together. The two
small documented JSON templates remain byte-identical at both the historical
`integrations.megatron.converters/examples` resource path and the canonical path;
a regression checks that equality. The historical guide redirects to the current
backend guide and identifies the canonical modeling resource. Native checkpoint
read, actual CPU safetensors export, dtype/scalar preservation, mapping rejection
and CausalMLP round-trip tests remain part of the affected selection.

Both Python profiles passed **79 cases with one explicit skip**: the optional
`megatron.bridge` package is absent. Python 3.13 took 21.71 seconds, receipt
`hebe-69/20261104T134910296103Z-megatron-ownership-cpu313-first`, fingerprint
`5b3437537cee9a3654fa97f809e2bf7d8d6ebf2e5e7dae646dfa165a0355b0c1`.
Python 3.10 took 11.00 seconds, receipt
`hebe-69/20261104T135018878754Z-megatron-ownership-cpu310`, fingerprint
`e53129b2d6e3d57f2856a4d4082d3ba731708c50ca2c488364e83277e4ea8468`.
Between those checks only a long test-script string was split into adjacent
literals for formatting; product bytes were unchanged. The 3.10 check uses the
existing dependencies read-only and explicitly asserts the active source origin.
No accepted environment was changed. Ruff check/format validation covers all
633 Python files. These are source CPU/constructed-native contracts. Final
installed resource/export checks and real GPU pretraining remain separate gates.


### Configuration mutation feedback after the second 4B profile failure

The reviewed feedback-corrected numeric candidate made 23 actual local requests
in 91.9 seconds but did not complete its revision chain. Its repeated revision
changed `config.x` and the immutable `version` field. The original allowlist
rejected that proposal, and no successful improvement was published. The original
`numeric-fixed-real-4b-feedback-host-1` receipt retains the failure, confirmed
owned job cleanup, server reaping/listener closure and unchanged runtime inputs.
No model retry is included in this correction.

Inspection of the actual transcript showed that `read_context` returned no
context files and `read_candidate` returned the configuration with empty text-edit
instructions. The structured adapter's allowlist/preservation guidance was not
connected to these file tools. The configuration file adapter now exposes that
trusted scope using the actual `files["agent.json"]` format; the old graph proposer
keeps its own envelope format. Rejections identify allowed and forbidden changed
JSON paths without returning field values. The original reconstruction equality
check remains the authority. Identity fields, unlisted nested fields and new keys
remain forbidden; Diana's additional native-runtime guard is unchanged.

Six new regression cases failed against the old runtime on missing guidance/path
feedback. Both final Python 3.10 and 3.13 affected selections passed **92 cases,
zero skips**, including existing revision, evidence, recovery and native-policy
contracts. The new cases check unchanged parent/history after rejection and accept
only the corrected allowlisted edit. The first repaired run retained 57 passes
and five fixture failures because the test compared the repository's tuple result
to a list; only that assertion changed. Final receipts are
`hebe-69/20261104T135841080048Z-configuration-feedback-final313` (0.74 seconds)
and `hebe-69/20261104T135853794774Z-configuration-feedback-final310` (0.81 seconds),
both binding fingerprint
`977997493cb53c94f71d5633082ea6743b1240a9babb859965cb6918941b293a`.
The negative receipt is `20261104T135730565910Z-configuration-feedback-old-runtime-negative`.
These tests establish safe feedback and unchanged enforcement, not real-model
competence. A new installed combination and explicitly authorized profile remain
required before another actual model acceptance attempt.

### SFT/GRPO methods, optional engines and Diana sampling ownership

The next bounded slice moves 25 existing modules to their responsibility owners:
whole-trajectory SFT selection to `model_opt_methods.sft`; per-episode GRPO
advantage projection and strict update evidence to `model_opt_methods.grpo`;
native verl execution, process jobs, HF rollout, exports and replay to
`backends.verl`; and explicitly selected Diana sampling/collection adapters to
`integrations.diana.training`. Supported old leaf imports share exact module
objects, classes/functions and pickle resolution. Historical module commands
preserve argv, signal handling and entry calls. Internal workers select the
canonical backend. No trainer algorithm, grouping, data masks, native update,
checkpoint requirement, cleanup rule or continuation capability was changed.

The independent parity record compares all 25 complete module ASTs after only
qualified owner substitution and import ordering. All four Hydra YAML resources
and both reviewed Diana/verl pins remain byte-identical. The explicit supported
Hydra package remains `alphahebe.backends.verl.configs`; callers must not
infer recipe directories from implementation-module file locations.

The first focused Python 3.13 gate passed 125 tests with seven explicit optional
native/verl skips. The first complete affected host runs retained 12 failures
on Python 3.10 (508 passed, 10 skipped) and two failures on Python 3.13
(428 passed, 24 skipped). Two cost fixtures substituted only the old module key,
so the canonical backend correctly rejected their synthetic checkpoint; the
fixture now patches the supported shared module's actual function. Ten actual
child-process cases had a stale exact source-path assertion after the worker
move. Only that expected path changed. Their original receipt, CPU checkpoint,
tamper, timeout, failure and cleanup checks remain. Product bytes were unchanged
between those failed runs and the final repeats; failures were not excluded.

Final source-bound affected results are **520 passed / 10 skipped on Python 3.10**
(48.91 seconds) and **430 passed / 24 skipped on Python 3.13** (10.79 seconds).
The 3.10 gate uses the frozen rich dependency profile read-only with the active
source origin explicitly asserted. It exercises actual child isolation and
CPU checkpoint/export mechanics with clearly constructed native/GPU seams.
The 3.13 profile lacks pinned verl, so additional native configuration/data/engine
cases are explicitly skipped. Both profiles skip vLLM/GPU-specific rows. The
separate actual Pi tool-transport case also skips because the selected command
omits its Node/SDK opt-in; this is a **Mac-capable pending row**, not a server-only
limitation. Final installed-wheel, real-model fixed/adaptive and Linux/GPU gates
remain separate and are not implied by these results.

Evidence: `training-owner-parity.json` (`f2919aae0382d895203516ce0668ba0f61b9279fe27ebbb8f08e4b38e100a179`),
`training-owner-first-attempt-disposition.json`, and host wrappers
`20261104T142109836088Z-training-owners-final-host310` /
`20261104T142131626115Z-training-owners-final-host313` under the task's
`hebe-69` evidence directory. The local source snapshot remained unchanged
through each run; accepted environments and provider pins were not mutated.

### Versioned in-process application port

`api` exposes API version 1 with lazy exact-object exports
for existing fixed/numeric workflows, authoritative job/history operations,
optional training entries and checkpoint operations. Explicit training-resource
queries preserve the existing Hydra package URIs and do not load native engines.
The facade introduces no job store, dispatcher, argument conversion or training
continuation. The [service contract](../guides/improvement-service.md) lists the frozen
operation names for the coordinated Core application migration.

The source gate passed **52 tests without skips on Python 3.13** and **36 tests
with 16 explicit skips on Python 3.10**. All new service tests passed on both.
The minimal 3.10 lifecycle profile has neither Core CLI nor Torch: eight legacy
CLI admission rows and eight direct Torch/DPO admission rows therefore skip;
those existing direct-owner contracts have separate rich-profile evidence.
The source tests cover cold imports, exact callable/signature identity, resource
queries, unsupported capability refusal, actual durable read/reconcile/cancel
and reopening without dispatch, and preservation of the original native
admission exception. The first run retained one test-fixture error: it treated
the lifecycle event sequence as immutable across reconcile/cancel. The corrected
assertion checks stable job/request identity and the exact current stored record.
No product behavior changed to satisfy that fixture. Installed Core client
qualification remains separate from these source contracts.

### Actual bounded fixed numeric profile on the immutable feedback candidate

The separately installed Hebe candidate
`0e20e79894e0cd5a095efe43b55695363c1874d3` (same tree as the configuration-feedback
slice `72aec73`) passed the reviewed one-attempt local profile with Qwen3-4B
Q4_K_M, llama-b11960 and Pi SDK 0.85.1. Its Hebe wheel SHA-256 is
`101acccb8781d533aaa2ff66045c20a09e38d4aef74e07bb05989f3c01f87737`.
The selected Core artifact remains the explicitly bound `2c6e5216` provider.
The actual model made 23 generation requests, used six trials and selected
`x=2`: the declared numeric objective changed from 14 at `x=0` to 10.
The job took 102.16 seconds. Original bounds remained 48 generation requests,
1024 output tokens, 32768 context, 64 tool calls, one iteration, six trials and
600 seconds; no fallback or hidden reroll was added.

This run verified actual artifact publication, independent post-selection
measurement, loaded configuration/history, identity/refusal behavior, and
zero extra generation requests on duplicate submission/readback. Owned job
cleanup, server exit/reaping/listener closure, and installed package/SDK/model/
backend identities passed. It proves improvement on this declared numeric
objective, not general optimizer quality, adaptive acceptance or GPU training.
The three prior failed fixed attempts remain unchanged in the evidence history.

The authoritative report is `numeric-fixed-real-4b-configuration-host-1/report.json`
under the task's `hebe-69` evidence directory, SHA-256
`8be29bf08e63dbf211c769080260fa1610c47b1518d61e32ff05965cd561f265`.
It binds the immutable candidate above; later ownership/service commits do not
inherit installed or real-model acceptance without explicit final-combination
checks. Real adaptive acceptance remains pending a separately frozen profile.

### Improvement control, workflow and decision protocol ownership

The next S5 increment moves the unchanged plan/observation/job contracts,
serialization and admission/accounting implementation to `lifecycle.contracts.improvement` and `lifecycle.admission`.
`workflows.improvement` owns the campaign orchestration. The three neutral
runtime protocol/result definitions live in `lifecycle.contracts.runtime`, so Pi transports
consume no workflow or historical improver module. Four historical leaves remain
exact module aliases; class identity, monkeypatch targets and old pickle lookups
remain intact. Existing wire identifiers, decisions, journal records, budget
reservation, measured settlement and uncertain-dispatch refusal are unchanged.
The existing loopback tool server remains with its unchanged tool-admission
implementation in this bounded increment; no new transport or journal authority
was introduced.

The parity record checks all four complete non-import module bodies, their exact
expected import sets and all three extracted class ASTs. Nine new tests cover
cold provider/runtime imports, exact old/new leaf identity and historical pickle
resolution. The pure initial gate passed 158 tests. Complete affected host gates
then passed **275 tests without skips on both Python 3.10 and 3.13** in 13.17 and
13.21 seconds respectively, including actual loopback and owned numeric workers.
Both runs kept the source snapshot unchanged. Independent review accepted the
exact 18 runtime/test paths. This is source/contract acceptance, not a new
installed-combination or adaptive-model result.

Evidence: `improvement-owner-parity.json` (`b3260d344a4935accc48bcb05d30a6c643675d7e1fb145053936691306bf0a2e`),
`improvement-ownership-independent-review.json` (`044cbcb59400de48c08a3590ffdf600d4cde498e58c37db3c96ea4f75d0f6477`),
and host wrappers `20261104T144446489649Z-improvement-ownership-host313` /
`20261104T144512085227Z-improvement-ownership-host310` under `hebe-69` evidence.

The separate Mac-capable Pi transport row subsequently passed **one test without
skips** on the prior service snapshot `e236d91`, wrapper
`20261104T143728837825Z-actual-pi-training-transport`. It uses the pinned real
Node/Pi SDK with a constructed local model endpoint and training seams, and
verifies their identities before and after. It does not run an actual model or
trainer and does not turn the native/GPU skips into passes.

### Numeric capability disclosure before the adaptive model gate

The numeric capability now publishes the existing seed/finite-timeout schema
and the already-enforced parent/evidence, empty-data, strict objective-validation
and measurement-budget requirements. The actual model can inspect these through
the ordinary `capabilities` tool before choosing an action. The description
contains neither an answer value nor a scripted submission; retain/stop remains
valid. Admission, job dispatch, measurement, status and refusal code are unchanged.

The final source gate passed **145 tests without skips on both Python 3.10 and
3.13**, including one valid plan stopped at the actual reservation boundary and
11 invalid variants that create no jobs. Replacing only the catalog method with
its exact prior implementation makes the final disclosure test fail while all
11 refusal controls pass. Initial test preparation failures (omitted explicit
fixture auth-variable name and incorrect tool-envelope indexing) are retained
and were fixed only in the test. No model execution occurred in this slice.

Evidence: `numeric-capability-independent-review.json`, final gates
`20261104T145122536484Z-numeric-capability-final313` /
`20261104T145146193044Z-numeric-capability-final310`, and exact old-catalog witness
`20261104T145213221027Z-numeric-capability-final-old-catalog-negative` under the
`hebe-69` evidence directory. A separately frozen installed profile must still
prove the real runtime chooses a job and a subsequent decision from returned
measurements within the original declared limits.

### Fixed workflow ownership and stable factory identity

Eight complete fixed-pipeline modules now belong to `workflows.fixed`. The
historical `pipeline` package keeps exact leaf aliases and existing command
forwarding. Three callable-binding functions live in `_internal.bindings` and
six Pi target-identity functions live in `integrations.pi.target_identity`;
Diana replay consumes those lower-level owners instead of fixed workflows.
The application service and numeric jobs use the canonical fixed owners.
Whole-framework implementation hashing and output-directory protection retain
their original scope after the directory move.

The pre-repair witness exposed three cold/warm identity failures: a declared
legacy factory hashed its wrapper before import and its canonical implementation
after import. An exact eight-module source-owner map now makes that identity
stable without changing the declared reference. External factories retain their
existing lookup and source-edit detection; unlisted legacy modules gain no alias.
Old code digests remain different and are not reinterpreted as current bindings.
The parity proof preserves all eight complete non-import bodies, their expected
import sets and nine extracted functions, apart from this reviewed lookup and
two directory-depth adjustments.

The final rich Python 3.13 host gate passed **306 tests with four explicit
installed real-Pi/native/source opt-ins skipped** in 32.85 seconds. Its pinned
Node and SDK were exposed explicitly, so 13 Node-dependent rows and two SDK
transport rows excluded by the first environment setup actually ran. Those
transport tests use constructed endpoints and do not claim real generation or
training. The final cold-import/ownership selection separately passed 17 tests.
The source snapshot stayed unchanged throughout each run, and independent
review accepted the complete runtime/test slice.

Earlier failures are retained: the first 3.13 selection had one order-dependent
test assertion against the shared interpreter's imported modules. The corrected
test constructs the real numeric recipe in a fresh isolated interpreter with a
finder that rejects any Diana/Apollo import. The first 3.10 profile had no Hebe
installation for isolated child processes and carried a Diana revision that
correctly failed the old trusted pin; the attempted minimal replacement could
not collect explicitly selected Diana replay tests. Neither attempt is a 3.10
candidate pass, and no production admission was relaxed. A correctly provisioned
final six-wheel 3.10 gate, the four native opt-ins and final installed/model
qualification remain required.

Evidence under `hebe-69`: `fixed-owner-parity.json` (SHA-256
`0e3310db1e321d5669aadca54dc57894cedb271b679ea70877e7fbbea167838e`),
`fixed-ownership-independent-review.json`,
`20261104T145849293910Z-fixed-factory-cold-warm-negative`,
`20261104T150824202538Z-fixed-owner-import-boundary-final313`, and
`20261104T151008674756Z-fixed-ownership-host313-corrected`.

### Optional Pi/Podman loopback selection

The optional Podman improver transport previously selected slirp4netns even on
Podman 6, where that transport is removed. An omitted network now asks Diana's
public `PodmanCLI.host_loopback_network()` at execution; the provider selects
its supported isolated loopback mode. Explicit networks and already-declared
endpoints are not changed, and no automatic host-network fallback is introduced.
The URL helper accepts an explicit network and maps only HTTP loopback endpoints
to the corresponding slirp gateway or pasta host alias. Non-loopback,
credentialed and HTTPS URLs, plus host/custom-network addresses, stay unchanged.
The existing no-keyword URL helper retains its historical slirp gateway.

The live fixture example resolves the network before starting endpoints, uses
the same selected network for both URL conversion and container creation, and
journals the effective choice. Explicit host networking still records its
isolation deviation. This example's job outcomes remain fixtures; it is not the
standalone real numeric adaptive acceptance path.

Both Python 3.10 and 3.13 source gates passed **40 tests without skips**, including
version-selection timing, unchanged explicit configuration, refusal before
container creation, owned cleanup and local SDK contracts. Running the selected
new default-network tests against the exact pre-fix module produced two failures
with four explicit-network controls passing. Independent review accepted the
three source/test paths. No container or model was run for this source gate;
actual supported Podman 6 execution requires the forthcoming exact Diana artifact
and its reviewed Hebe pin/anchor. The standalone local SDK profile is unaffected.

Evidence under `hebe-69`: `podman6-consumer-independent-review.json` (SHA-256
`8033e77d627c94a1e1a5cf5b0e292ad7f70eeccf6c05cd3bbacd65e79ce3316c`),
`20261104T152529142614Z-podman-network-contracts313`,
`20261104T152554069126Z-podman-network-contracts310`, and
`20261104T152543051116Z-podman-network-old-default-negative`.

### Diana capture API and deliberate local candidate binding

Native training now requires Diana's public `harness.capture` API version 1 before
allocating its agent or policy server. It validates the returned native record
through the provider's exact `TrainingCapture.from_dict` reader after the existing
policy, model, task, plan and attestation comparisons. Training projection uses
that reader only for the Diana native wire namespace and binds its task/sample
identity to the scored row. Hebe's own schema-less model/OpenCode captures retain
their existing owner and behavior. Projection does not replace original metadata
with a reserialized record, so omitted private `calls` remain omitted.

The explicitly authorized **local candidate** is Diana source
`da4a2b6f81d26ecbea67cfd857f0282a328447f5`, wheel SHA-256
`2a62b15daadd07724ff199b5b239b84cf1bddc26f39394fe2b8eddce9e0e5721`.
The unchanged anchor freezer reproduced all 861 source and 856 shipped member
hashes and exactly the new packaged anchor. This is a deliberate pin/anchor
transition, not an incidental dependency upgrade. Publication is still pending;
this local identity must be preserved or explicitly rebound at delivery. Existing
pin, clean-source, wheel RECORD, worker equality and replay refusals are unchanged.
Apollo native API v1 remains a separate integration.

Focused source contracts passed **122 tests on each of Python 3.10 and 3.13**,
with two real-container cases explicitly deselected. They cover cold optional
imports, missing/transitive dependency refusal, strict API version, actual native
capture projection without private calls, invalid wire/usage/attempt/row identity,
unchanged Hebe capture, and existing provenance/anchor rejection. Substituting the
exact old projection yields five required validation failures while its valid-row
control passes. These are explicit-source tests using unchanged historical
ordinary dependencies, not installed-wheel or native execution acceptance.
An exploratory verification with source imports over old installed Diana metadata
correctly refused the mixed origin; the final fresh combination must verify its
own actual installation. No guard was relaxed to make that profile pass.

Evidence under `hebe-69`: `s6-candidate-anchor.json`,
`s6-source-overlay-provenance-refusal.json`,
`20261104T154213248799Z-s6-native-capture-source313`,
`20261104T154306477549Z-s6-native-capture-source310`,
`20261104T154332632994Z-s6-native-capture-old-projection-negative`, and
`20261104T154446817453Z-s6-candidate-anchor-reproduction`.
Independent review accepted all seven source/test/pin files and independently
recomputed both complete file maps; receipt
`s6-capture-consumer-independent-review.json` has SHA-256
`11cc56a1b764b36a8d846dd1210fca42b79ff9064ff1ed99339c120bd88dce25`.

### S8 navigation and declared profile boundaries

New root installation/development guides and ownership, tests, examples and docs
indexes describe the implemented owners, exact compatibility leaves and explicit
resource packages. The packaged module map now points to the canonical fixed,
adaptive, control, method and backend owners. Existing test paths, baseline
presets, optional examples and historical receipts are retained; no empty setup
framework or duplicate configuration authority is introduced. The root README
identifies its previous approved installation recipe as historical and directs
new candidate users to the final combination register rather than implying that
the old wheel satisfies the new pin.

These documentation and local-link checks establish discoverability only.
Final installed resource/example checks, rich Python 3.10/3.13 qualification,
Core CLI/new-provider contracts, actual native execution and the separate real
adaptive decision profile remain open until their exact candidate receipts pass.
The prior successful fixed local-model run remains bound to its original wheel;
it does not silently qualify every later ownership or provider change. S10 CUDA
changed-weights/reload acceptance is still a separate Linux/NVIDIA gate.

Local checks validated nine documents, 104 relative links and 11 declared source
resource locations. Full Ruff check and format checks passed for 691 files.
The first navigation helper attempt finished its checks but used an incorrect
external report destination; that helper-only error is retained and the corrected
attempt passed without source changes. Evidence:
`20261104T155004728119Z-s8-navigation-static-final` and
`20261104T155005061827Z-s8-final-source-static`.
A separate test-only correction derives the capture cold child's root from the
actually imported package, preserving installed-harness isolation. Its 15 tests
passed on both interpreters; independent review accepted the exact two-line delta
in `s6-capture-import-origin-independent-review.json` (SHA-256
`29f9a7ec76af381850b649839f9c9a336a4843abe3f4cdb513c9b5761145fa4d`).

### Offline-only CI transport correction

The server-delivery audit found that the existing consumer workflow still logged
into GHCR automatically and that the artifact workflow published on main pushes.
Consumer jobs now require an explicitly staged absolute offline bundle path and
use the existing hash-bound `--bundle` verifier without registry authentication
or fallback. All four jobs, Python matrix entries, package selections, candidate
exemption, install constraints and test commands remain present. Missing inputs
fail preparation. Registry publication is an optional manual opt-in, defaulting
to false, consistent with the other provider repositories.

The hosted `ubuntu-latest` jobs still need an approved per-job staging mechanism;
an operator-local path or repository variable does not supply their files. No
hosted CI success is claimed. The historical artifact manifest and Diana trust
anchor are unchanged, and no current candidate is relabeled as Linux-qualified.

Focused local verification passed **11 tests, zero skips on each Python 3.10 and
3.13**. Actual workflow shell steps refused empty, relative and absent bundles
before commands ran; the valid step fetched the real historical approved wheels
with only Python on PATH. Existing tests also exercised fresh constrained wheel
installation, unselected-provider refusal and wheel tampering. These transport
results do not qualify the new runtime combination or live Linux/model flows.
Full Ruff lint passed. The changed test file passes formatting; full formatting
reports one pre-existing unchanged assertion layout in
`tests/unit/workflows/improvement/test_local_pi.py`. The product suite was not rerun for
this workflow/documentation-only correction. XML/log evidence is retained as
`server-s10/20261105-a100-02/hebe-offline-ci-{310,313}`.

The subsequent formatting-only follow-up normalizes that existing assertion with
the pinned Ruff 0.15.6 formatter, without changing behavior. Full Ruff lint and
format checks now pass; no known formatting failure remains in this delivery.

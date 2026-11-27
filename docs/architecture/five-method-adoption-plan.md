> Historical example commands: the Python/YAML example runners in this guide are retired. Use the [current shell launcher guide](../guides/quickstart.md) for new runs; historical commands require the [original source](https://example.invalid/private-reference).

# Five-method componentization and single-problem adoption plan

Status: implementation and evaluation plan, updated 2026-11-10; no implementation
or experiment result is established by this document. Code assessment baseline:
`773f320794c3dd830826dfd05e1875477ba93e40`.

This plan specifies the implementation direction in [issue #80](https://example.invalid/private-reference)
and complements [lifecycle-bound strategy skills](lifecycle-strategy-skills.md).
First decompose and qualify the five existing methods: **GEPA, Meta-Harness,
TextGrad, SkillOpt, and AFlow**. Add further mechanisms only after the engineering,
real-execution, and improvement gates below pass. The literature inventory is a
source of reusable mechanisms, not a queue of whole systems to import.

**The first effectiveness milestone is single-problem optimization.** Freeze one
ALE-Bench problem and the target model; use public seeds for search feedback and
private seeds for independent evaluation. Repeat complete optimization runs to
measure stability on that problem. Cross-problem generalization is a later phase,
not a prerequisite for completing this milestone or starting subsequent adoption.

## 1. Components and execution authority

The decomposition unit is a decision or update with inspectable inputs, outputs,
state, and failure behavior. Expose a public tool only when it has an independent
caller and a testable contract; not every internal function needs a tool wrapper.

| Component | Responsibility | Boundary |
| --- | --- | --- |
| Improver skill | Guide Hebe on when to use a strategy, which evidence to inspect, which tools to call, and how to interpret results. | Guidance cannot grant permissions, calculate authoritative scores, or replace executable algorithm rules. |
| Operator tool | Perform a bounded local operation such as evidence projection, one rewrite, or candidate validation. | Declare inputs, outputs, side effects, cost, and errors. |
| Algorithm tool | Apply a decision/update rule or coordinate operators with explicit state and stopping rules. | Keep coverage, gradients, tree policies, and numerical rules code-owned. |
| Optimization recipe/workflow | Compose compatible steps; orchestrate Hebe, target execution, and Diana; bind allowed edits, evidence, budgets, and final evaluation. | Distinct from the target agent's own runtime workflow. |
| Target artifact/runtime adapter | Materialize and load the authorized prompt, extension, or configuration, with version identity. | An improver skill does not create a new target edit capability. |

Use characteristic skill IDs and attributed method recipes. Keep parent selection,
task selection, admission, and continuation as separate decisions. Reuse current
[optimization owners](../../alphahebe/optimization/methods/agent/README.md), controllers, journals,
artifact adapters, and public Diana ports; do not create five parallel engines.

Before optimization, the outer workflow freezes editable components/paths/fields,
allowed operations, immutable model/runtime/evaluator bindings, authorized strategy
choices and their skill/tool hashes, data visibility, budgets, and stopping rules.
Tool and artifact guards enforce these constraints before execution; prose alone
is insufficient. Switching an authorized strategy cannot change an outstanding
comparison, task identity, checks, edit scope, or remaining budget.

The detailed loading design retains fresh phase-scoped sessions with bounded
handoffs through existing transports. Code-only steps need no model call. A new
context/call structure is an explicit new mode, not stochastic parity with the
old conversation. Native full-loop adapters can remain migration references or
bounded tools, but wrapping those loops does not complete step decomposition.

### Shared step contracts

| Step | Input | Output and owner |
| --- | --- | --- |
| Read evidence | Target/candidate, execution/task references, authorized scope. | Available trace content, measurements, and provenance through Hebe's evidence adapter. |
| Diagnose/edit | Component, authorized evidence, selected skill, model capability, budget. | Evidence-linked hypothesis or edit proposal and actual costs; no invented scores. |
| Submit candidate | Parent ID, component, operation/content, frozen edit policy. | Validated immutable candidate/digest and diff, or rejection, through artifact/mutation owners. |
| Execute/measure | Candidate, frozen task occurrences, execution limits, measurement protocol. | Diana execution receipt, trace references, measured values or explicit failures, and costs. |
| Decide/update search | Measured results, eligible candidates, method state. | Parent/batch/admission/continuation decision and updated method-owned state. |
| Finish/promote | Search-selected candidate, stopping reason, evidence references. | Outer controller's independent evaluation and promote/retain decision. |

Stateful tools declare artifact compatibility, required evidence fields, state
schema, upstream version, recovery support, and failure semantics. Pass verified
IDs/artifacts across steps, not only natural-language summaries. Keep each layer's
existing ledger, with clear charging responsibility, deduplication, and ID-based
reconciliation rather than introducing another authority database.

```mermaid
flowchart TD
    W["Outer workflow: scope, protocol, budget, final gate"]
    H["Hebe improver: authorized evidence + strategy skill"]
    T["Operator / algorithm steps"]
    C["Validated candidate: parent + artifact digest"]
    D["AlphaDiana: load and execute target"]
    P["Pi / OpenCode / DeepSeek harness; fixed model"]
    R{"Frozen measurement scope"}
    E["Development traces + measurements + costs"]
    F["Outer independent evaluation and promotion"]
    W --> H
    H --> T --> C --> D --> P --> R
    R -->|"development only"| E --> H
    R -->|"protected evidence"| F
    W --> F
    C -->|"search-finished submission"| F
    F -->|"independent execution request"| D
```

Protected results remain with Diana/the outer gate. They never enter the
development-evidence return path, including through trace references or errors.

## 2. What to extract from each method

These are proposed step responsibilities, not existing public APIs. Shared
contracts do not require identical internal state machines.

| Method | Improver skill | Steps and required ordering | State/dependencies to preserve | Specific verification |
| --- | --- | --- | --- | --- |
| GEPA | Reflect on observed failures while preserving successful behavior. | Coverage parent selection → task sampling → reflection → component edit → same-batch measurement/admission → full selection update; merge has its own branch. | Per-task matrix, coverage/frontier, RNG, ordered occurrences, component cursor, merge lineage. | Fixed-input parent/batch/admission/merge parity; measured eligibility; default and supported ComBEE configurations; budget/recovery accounting. |
| Meta-Harness | Form source-repair hypotheses from implementations, history, and failures. | Project authorized archive/source → choose eligible parent → propose source replacement → validate → execute → archive/update frontier. | Measured archive, parent/source digest, best/frontier, journal; distinguish native and agent-driven recipes. | Allowlist enforcement; actual candidate loading; no-submission versus invalid candidate versus infrastructure failure; interrupted/replayed execution. |
| TextGrad | Attribute authorized feedback through actual dependencies to the declared variable. | Forward graph for prompt/question/response → loss → aggregation/backward → one TGD update → validation/rollback. | Actual graph/gradient, shared prompt, minibatch, current/best, engine lifecycle; preserve `tg.sum`, tie behavior, and rollback. | Backward sees real target output; aggregation/call count, ties and regression; engine lock/restoration after exceptions/concurrency; no gold leakage. |
| SkillOpt | Contrast successes/failures, retain useful rules, and justify revisions. | Organize positive/negative cases → actual analyst → merge analyses → full rewrite → selection gate/keep-best. | Evidence-to-rewrite lineage, batch, current/best, upstream runtime state and model-bridge identity. | Both evidence classes consumed; valid reward range; budget errors escape fallback; bridge cleanup; identity-safe recovery and internal versus outer gate distinction. |
| AFlow | Use observed errors and prior modification experience to revise allowed configuration. | Official parent/tree policy → experience construction → candidate generation/validation → execution → tree/experience update → select/stop. | Tree/round, parent digest, experience, real trial score, repeat limits, upstream revision. | Official selection remains executable; node score binds a real controller trial; repeated proposals, unknown trials, budget/error propagation, unsupported resume. |

Preserve TextGrad's graph/backward/TGD relationship and AFlow's tree/experience
relationship. They are not interchangeable critic prompts. SkillOpt currently
calls an upstream full trainer, and AFlow an upstream full search: real step
adapters must be extracted before generic composition is advertised.

An example later composition is GEPA parent/task selection + SkillOpt-derived
success/failure analysis and one rewrite + shared validation/Diana execution +
GEPA admission. Give it its own recipe and provenance; compare it with the
reference recipe. Do not nest the entire SkillOpt loop inside GEPA reflection or
claim the hybrid is an unchanged implementation of either method.

Current code: [GEPA](../../alphahebe/optimization/methods/text/gepa/engine.py),
[Meta-Harness](../../alphahebe/optimization/methods/text/meta_harness/optimizer.py),
[TextGrad](../../alphahebe/optimization/methods/text/textgrad/optimizer.py),
[SkillOpt](../../alphahebe/optimization/methods/text/skillopt/optimizer.py), and
[AFlow](../../alphahebe/optimization/methods/text/aflow/optimizer.py).

## 3. Current capabilities and integration gaps

Native adapters and [agent-driven feature recipes](../guides/agent-driven-optimization.md)
are different paths; the latter does not execute the native GEPA/Meta-Harness
loops. Inventory method × entrypoint × artifact × semantics × tests before
claiming parity. Current packaged skills are only `diagnose`, `optimize`, and
`model-training`; stage loading/catalog bindings are work to implement.

GEPA/TextGrad/SkillOpt currently register `prompt/text/plain`. SkillOpt's bridge
uses full rewrites, disables meta-skill/slow update, and projects single-turn
`text_qa`; it is not complete skill-package or general multi-turn support.
TextGrad has no qualified durable resume. AFlow's current Diana edit allowlist
is `system_prompt/max_tokens/reasoning`, not arbitrary topology; its current
resume request is rejected. Native source edits replace allowlisted JS/TS files,
not arbitrary added/deleted files. Preserve these explicit capability limits.

Some text adapters feed algorithm-side zero penalties for invalid samples/scoring
errors. Preserve the underlying execution status: penalties are not valid measured
zero scores. Record intentional contract repairs separately from equivalence tests.
The [measurement observation adapter](../../alphahebe/integrations/diana/runtime/measurement_observation.py)
has unresolved trace references marked unavailable; use or qualify a readable
authorized projection. A stored URI alone does not prove Hebe read a trace.

Here Pi/OpenCode/DeepSeek denote the **target harness**, not the improver backend.
Fix the improver model/backend first. `deepseek_harness` does not require DeepSeek
weights. Existing recipes provide a Qwen target-model starting point, subject to
endpoint/tool-call/reasoning compatibility checks.

| Target | Verified starting point | First edit surface | Work needed |
| --- | --- | --- | --- |
| Pi | Native configuration/source execution; GEPA and Meta-Harness baseline recipes. | Prompt, authorized JS/TS extension, proven effective configuration fields. | Real Diana text bridge for TextGrad/SkillOpt and stage integration. |
| DeepSeek harness | Shared native configuration/source executor; unchanged baseline and parameterized native tests. | Prompt, authorized extension, supported configuration. | Method-specific recipes, native trace/effect acceptance, endpoint checks. |
| OpenCode | Pinned Diana has native `opencode` with prompt, agent Markdown, and skill-folder inputs. | Prompt only initially. | Fixed-model optimization entrypoint, artifact/measurement binding, actual injection checks; source and full packages remain later work. |

The [baseline CLI](../../scripts/run_baseline.py) only lists Pi/DeepSeek, and
[Diana optimization](../../alphahebe/integrations/diana/optimization/optimize.py) directly
accepts GEPA/AFlow/Meta-Harness. Five registry names do not mean fifteen integrated
method-target combinations. Reuse ordinary Diana OpenCode execution; harness
optimization does not require its checkpoint/GPU training path. Check fields are
actually consumed by each host; a shared `reasoning` allowlist is not evidence.
Use the [reviewed Diana pin](../../alphahebe/integrations/diana/pin.json), not an
incidental provider upgrade. Its [OpenCode source](https://example.invalid/private-reference)
provides the native starting point.

TextGrad forward and SkillOpt rollouts must consume the actual target execution.
An adapter's separate plain-LLM QA call is not native-harness improvement. Likewise,
editing a solution program and submitting it to a judge is not harness improvement:
Hebe edits the harness, then that target generates a new solution through Diana.

## 4. Implementation sequence and first experiment matrix

| Phase | Deliverable | Exit condition | Rough engineering effort |
| --- | --- | --- | --- |
| P0 | Five-method baseline/capability ledger, reference configurations, dependencies, known gaps, budget protocol. | Reproducible baseline paths; separate known failures, skips, and unknowns. | 2–3 person-days |
| P1 | Catalog/resources, recipes, phase dispatch, edit/evidence grants, state/accounting. | Actual hashed skill loading; incompatible combinations reject before effects; evidence and recovery verified. | 5–7 |
| P2 | GEPA then Meta-Harness reference recipes and real step bindings. | Distinct measured candidates, different search decisions, independent gate, failure/retain/recovery coverage. | 5–8 |
| P3 | TextGrad and SkillOpt steps plus real Diana text bridge. | Preserve update/validation/state semantics; callable tools and correct agent usage. | 5–8 |
| P4 | AFlow within current supported edit scope. | Official tree semantics, actual configuration effects, explicit unsupported topology/resume. | 3–5 |
| P5 | Joint engineering qualification, native runs, comparison and confirmation report. | Engineering gates below plus the separate stable-improvement gate before expansion. | Engineering 5–9; confirmation estimated separately |
| P6 | One additional gap mechanism per batch. | Gate in section 7 first; then each batch concludes adopt/experimental/do not adopt. | Small mechanisms approximately 3–7; new runtimes separately |

The original estimate totals **25–40 engineering person-days**, roughly 4–6 weeks
for two engineers with working environments. It excludes newly identified OpenCode
entrypoint work, environment rebuilding, and statistical confirmation costs; size
those in P0 using actual gaps and pilot costs. No schedule guarantees positive
research results. Test every slice as it lands; P5 is final combined qualification,
not the first test run. Keep old supported routes until migration acceptance.

First qualify unchanged baselines and a controlled distinct artifact on all three
targets. Then use one frozen ALE problem across the following cells, preferably
the existing [ahc027 configuration](../../tests/fixtures/legacy_examples/comparison_recipes/pi_qwen_gepa_ale.yaml)
after P0 confirms it runs. Each cell starts from its own target's baseline.

| Method | Primary target | Additional first-round coverage |
| --- | --- | --- |
| GEPA | Pi prompt | Independently optimize DeepSeek and OpenCode prompts with the same algorithm recipe. |
| Meta-Harness | Allowed DeepSeek extension; Pi recipe can bootstrap debugging. | Pi source regression/reuse and a second edit mechanism beyond prompt search. |
| TextGrad | Pi prompt | Real target dependency feedback and shared text bridge. |
| SkillOpt | Pi single text artifact | Positive/negative evidence, rewrite, real execution, one compatible step reuse. |
| AFlow | Pi limited configuration | Official tree state and effective fields, qualified individually. |

Do not require a 5×3 performance grid. Cross-host recipe use means independent
optimization from each host baseline, not direct transfer of one learned prompt.
Change primary cells only before confirmation with a recorded capability reason,
not after inspecting final scores. Single-problem runs cannot establish multi-task
coverage benefits; retain multi-item deterministic fixtures for algorithm rules.
Repeated runs of this problem keep one task ID and distinct execution/sample IDs.

## 5. Engineering and real-execution evidence

| Level | Question | Required evidence |
| --- | --- | --- |
| T0 | What actually exists and runs? | Exact baseline revision/configuration and capability ledger; failures/skips explicit. |
| T1 | Are contracts/permissions enforced? | Invalid edits, frozen model/evaluator changes, unavailable evidence, and invalid states rejected. |
| T2 | Are method semantics preserved? | Deterministic old/new step comparisons; intentional repairs documented rather than hidden by changed goldens. |
| T3 | Do composition/failures/recovery work? | Verified receipts, lineage, charging responsibility, deduplication; no unknown-effect retry or budget reset. |
| T4 | Does the real improver use the skills correctly? | Loaded hashes, actual evidence/context, legal tool calls, strategy-use cases; frontmatter tests are insufficient. |
| T5 | Does the real target execute and improve? | New artifact loading, fresh traces, separate old/new regression and new/unchanged effectiveness comparisons. |
| T6 | Is the delivered build qualified? | Fresh installed wheel/resources, optional dependency isolation, exact provider and worker provenance. |

Cover feedback-only versus strict/sequential repair, merge/perfect-batch skips,
exhaustion, invalid-zero distinctions, rejected proposals, and crashes around
submission/measurement/handoff. Preserve unresolved effects and explicitly reject
unsupported resume. Switching authorized strategies retains pending comparisons
and checks. Test incompatible artifact/step combinations before external effects.

Reuse existing tests, including [controller](../../tests/unit/control/test_workflow_controller.py),
[dispatch recovery](../../tests/unit/workflows/improvement/test_dispatch_recovery.py),
and [frozen evaluation](../../tests/integration/adapters/test_frozen_evaluation.py).
Official upstream packages with scripted models or marker tasks prove engineering
paths, not real improvement. Missing required runtime tests cannot pass by skip.
Follow [AGENTS.md](../../AGENTS.md) and [acceptance profiles](../../tests/profiles/README.md):
focused tests, applicable full suite, lint/format, clean wheel, and relevant runtime
qualification on the final candidate. Report CI separately, not as the delivery gate.

## 6. Single-problem effectiveness protocol

1. **Closed-loop smoke:** 1–2 optimization rounds per primary cell. Record skill
   hashes, tools, actual candidate loading, native trace/measurement receipts, and
   independent comparison. Require a distinct measured candidate; retaining the
   baseline is valid and is not a claim of improvement.
2. **Development pilot:** start with, for example, three independent complete
   optimization runs to estimate variance and cost. Reset to the frozen baseline
   each time. Three runs are not a universal stability threshold.
3. **Frozen confirmation:** preregister recipe, edit scope, one problem ID, metric,
   meaningful gain δ, tolerated regression ε, sample size/expansion and stopping
   rules, total cost cap, and public/private evaluation protocol before unsealing.

Compare unchanged target, old method reference where applicable, and the new
skill/tool/workflow recipe. Old versus new checks refactoring; new versus unchanged
checks improvement. If an old target integration does not exist, label it new
integration rather than inventing a reference. A representative equal-budget
with/without-strategy-skill ablation is useful, not mandatory in every cell.

Use ALE public feedback only during optimization and private seeds for final
comparison of precommitted candidates. Same-problem private seeds are evaluation
conditions, not unseen tasks. Cross-problem generalization is explicitly deferred.
[Existing benchmark contracts](../guides/benchmarks.md) still apply: validated EvoX
evaluators ignore train/test mode and cannot replace this independent assessment;
HLE-Verified is protected final audit, not required here or used as search feedback.

Repeat complete optimization, not just evaluation of one lucky artifact. Preserve
the hierarchy of optimizer randomness, fresh target executions, and evaluator
seeds. Report every planned run, including failures, baseline retention, and
non-promotion. Infrastructure errors are not task zero scores and cannot simply
be removed from the report. Keep private per-seed details out of improver context.

Choose the objective in advance: quality-first requires practically meaningful
quality gain with uncertainty supporting a positive effect; cost-first requires
quality non-inferiority within ε and a meaningful supported cost reduction. Do not
switch objectives after observing results. Inspect run-level dispersion, valid
solutions, regressions, latency, and failure rate; one extreme run is insufficient.
Use an uncertainty analysis matching the dependency structure, not traces as
independent optimization runs. Insufficient evidence is `inconclusive`; do not
relax thresholds or keep testing until significant outside the preregistered rule.

Final evaluation must not both choose a winner and prove that winner's gain.
Freeze the candidate rule/artifact before revealing final results; report all
predeclared candidates, including those not promoted. Do not report the same
evaluation's `max(parent_score, candidate_score)` as unbiased improvement.
Assessing the deployed result of that selection policy needs a further independent
audit. If final results drive recipe changes, those data become development
evidence and require a new confirmation protocol; do not silently reuse them.

Account separately for improver calls, internal reflection, target execution,
Diana judging, final assessment, phase handoffs, and failures/retries. Record
both evaluator calls and task occurrences: one aggregate-envelope call is not
one sample. Fix costs from actual pilot prices, not assumed endpoint prices.

## 7. Gate for expanding the method library

All conditions below refer to stable adaptation on the **one frozen problem**.
Cross-host qualification remains required; cross-problem generalization does not.

- [ ] All five existing methods have genuine step decomposition, engineering
  regression coverage, and at least one real target optimization loop.
- [ ] Pi, OpenCode, and DeepSeek each have verified candidate loading/execution,
  trace/measurement return, independent comparison, and at least one confirmed
  improvement path under section 6.
- [ ] At least two distinct mechanisms are confirmed effective, with one recipe
  qualified across hosts. Each method records confirmed improvement, no observed
  improvement, or inconclusive; not every method must improve every host.
- [ ] The final implementation/provider combination passes applicable T0–T6 and
  has a reproducible acceptance bundle with costs, regressions, failures, and limits.

Record recipe IDs, scope, code/upstream/provider revisions, skill/tool/config/data
digests, target identity, receipts, run counts/seeds, and pass/fail/skip/not-run/
inconclusive for every required check. Engineering-complete, real-loop-qualified,
and effective/default-ready are different statuses. Unconfirmed methods remain
experimental; a baseline-retaining technical success alone does not open P6.

If effects fail, investigate evidence access, actual edit activation, method fit,
improvement headroom, and budgets within these five methods. Do not compensate by
adding more method names. Once the gate passes, adopt one missing mechanism per
batch with an equal-budget control and an adopt/experimental/reject conclusion;
a negative later-batch result can complete that batch without entering defaults.

Potential later mechanisms include AGL-SKILL-style evidence-to-edit guidance,
Task-CoEvolve-style task selection, and ReMe-style experience maintenance. These
are conditional candidates, not commitments. Task selection and cross-task memory
require the next-phase multi-problem protocol. Full skill packages, arbitrary
workflow topology, model training, and new recovery capabilities remain separately
scoped work; this plan does not require reproducing any original paper's setup.

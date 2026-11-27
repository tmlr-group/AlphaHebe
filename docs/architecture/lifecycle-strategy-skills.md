# Lifecycle-bound strategy skills

Status: proposed design and implementation plan, not an implemented API.
Code baseline: `773f320794c3dd830826dfd05e1875477ba93e40`.

This proposal organizes optimizer-agent skills by lifecycle responsibility and
strategy characteristics. Method names identify provenance and named recipes,
not directories or execution authority. It extends the existing optimization
owners rather than introducing another RSI engine. This document-only change
does not move installed resources, change prompts, or enable a new strategy.

The first implementation milestone covers the five existing harness methods:
GEPA, Meta-Harness, TextGrad, SkillOpt, and AFlow. Its delivery order, actual
AlphaDiana target bindings, method-specific checks, and research acceptance are
defined in the [five-method adoption plan](five-method-adoption-plan.md), tracked
by [issue #80](https://example.invalid/private-reference).
That plan owns rollout and experimental gates; this document owns the proposed
component, loading, and recovery contracts.

The first effectiveness milestone is **single-problem optimization**, using
public feedback and private evaluation seeds for the same ALE-Bench problem.
Repeat whole optimization runs on Pi, OpenCode, and DeepSeek target harnesses;
cross-problem generalization belongs to the next phase. New method adoption
waits for the plan's engineering and stable single-problem improvement gates.
The wider catalog below records possible capabilities, not additional first-round
work: model-training extensions, arbitrary topology, and online memory are deferred.

## 1. Current implementation and scope

The [ownership map](ownership.md) and [four optimization responsibilities](optimization-modules.md)
remain authoritative. The current implementation already provides evidence-bound
diagnosis, bounded artifact mutation, paired measurements, repair checks, search
features, durable history, and separate protected final promotion.

Current skill loading is narrower than those lifecycle responsibilities:

- [`skills/__init__.py`](../../alphahebe/optimization/skills/__init__.py) loads only `optimize`,
  `diagnose`, and `model-training`. A bundle is instruction text plus its digest.
- [`AgentWorkflowOptimizer`](../../alphahebe/optimization/methods/agent/workflow.py) loads
  `optimize` and `diagnose` together for every session segment.
- [`AgentModelOptimizer`](../../alphahebe/optimization/methods/agent/model.py) loads
  `model-training` and `diagnose` together. Interrupted model search has no
  automatic session/training resume.
- The [Pi bridge](../../alphahebe/integrations/pi/bridge.mjs) and
  [bounded-chat session](../../alphahebe/integrations/providers/bounded_chat.py) inline all
  supplied bundles into the initial system prompt. Ambient discovery is disabled.
- The [pipeline parser](../../alphahebe/workflows/fixed/config.py) has no
  lifecycle-to-skill configuration. Unknown fields are rejected.
- Current wheel package data in [`pyproject.toml`](../../pyproject.toml) uses
  flat skill resource patterns. Nested lifecycle/subslot resources need explicit
  packaging changes and installed-wheel checks, not only source-tree moves.
- The named GEPA, TextGrad, SkillOpt, Meta-Harness, and AFlow adapters include
  separate Python optimization loops. They do not automatically consume the
  optimizer-agent skill bundles.

These are optimizer-agent instructions, not developer skills under `.agents/`
and not the target agent's deployable skills or memory artifacts. None of those
three namespaces may be implicitly discovered from another.

## 2. Lifecycle and ownership

| Component | Responsibility | Execution authority |
| --- | --- | --- |
| Improver skill | Guide Hebe's evidence interpretation, strategy choice, and use of tools. | Cannot grant permissions, perform algorithm arithmetic by assertion, or declare measured success. |
| Operator tool | Perform one bounded operation, such as evidence projection, one edit, or candidate validation. | Typed inputs/outputs, explicit effects, failure state, and budget accounting. |
| Algorithm tool | Apply a decision/update rule and maintain its required state; may call operators. | Coverage sampling, backward/update, archive or tree rules remain executable code. A whole-loop wrapper alone does not complete step decomposition. |
| Optimization recipe/workflow | Compose compatible steps and coordinate Hebe, target execution, and Diana measurement. | Freeze edit scope, evidence access, allowed bindings, budget, and final promotion policy before optimization. |
| Target runtime component | The prompt, allowed source/configuration, or other supported artifact actually loaded by the target. | Separate from improver skills and from the outer optimization workflow. |

Before optimization, the workflow binds the editable component/path/field set,
allowed operations, and immutable model/runtime/evaluator settings. Skills expose
these constraints to Hebe; tool guards and artifact adapters enforce them before
effects, and the runner verifies the resulting artifact identity. Strategy
switching cannot expand the scope. A component is editable only when both the
workflow authorizes it and the target adapter can apply and verify that operation.

The optional outer campaign observes the target, examines authorized capabilities
and budget, and chooses harness improvement, model improvement, investigation,
retain, or stop. Fixed recipes can enter an improvement branch directly.

Within an improvement job:

```text
bind target / permissions / budgets -> measure baseline
  -> search: select parent, tasks, components
  -> diagnosis: explain authorized evidence, freeze checks
  -> mutation: propose an artifact or invoke an authorized training recipe
  -> acceptance: measure, assess repair/preservation, analyze results
  -> search: admit, revise, reject, continue, or finish
  -> freeze selected version -> protected promotion -> retain or promote
```

Search supervises repeated operations; it is not just the last stage. Revisions
retain their original comparison anchor, tasks, checks, and authorized scope.
Artifacts, receipts, failures, rejected candidates, and decisions are recorded
throughout. Acceptance analysis inside search must not read protected promotion
observations. Final promotion is controller-owned and is not a selectable skill.

## 3. Proposed complete skill layout

The tree describes the target catalog, not files installed by this PR. Implement
strategies incrementally; do not add empty runtime packages or advertise unavailable
entries. Each deployable leaf is one self-contained `SKILL.md`.

```text
alphahebe/optimization/skills/
├── __init__.py
├── catalog.py                          # proposed typed declarations and resolver
├── lifecycle/
│   └── SKILL.md                        # invariant boundaries and handoffs only
├── planning/
│   └── capability-guided/SKILL.md       # choose authorized improvement/investigation
├── diagnosis/
│   ├── trajectory-reflection/SKILL.md   # explain local I/O and feedback
│   ├── success-failure-contrast/SKILL.md # compare positive and negative evidence
│   └── dependency-feedback/SKILL.md     # attribute feedback along observed dependencies
├── mutation/
│   ├── full-rewrite/SKILL.md            # replace the selected text component
│   ├── budgeted-local-edit/SKILL.md     # bounded insert/delete/replace operations
│   ├── source-patch/SKILL.md            # authorized executable harness changes
│   ├── workflow-edit/SKILL.md           # edit an executable workflow representation
│   └── authorized-training/SKILL.md     # choose and invoke a bound SFT/GRPO recipe
├── search/
│   ├── parent-selection/
│   │   ├── best-incumbent/SKILL.md
│   │   ├── example-coverage/SKILL.md
│   │   ├── archive-guided/SKILL.md
│   │   └── tree-expansion/SKILL.md
│   ├── task-selection/
│   │   ├── complete/SKILL.md
│   │   ├── seeded-shuffle/SKILL.md
│   │   └── epoch-shuffle/SKILL.md
│   ├── admission/
│   │   ├── strict-improvement/SKILL.md
│   │   └── measured-exploration/SKILL.md
│   └── continuation/
│       ├── feedback-only/SKILL.md
│       ├── repair-until-pass/SKILL.md
│       └── sequential-repair/SKILL.md
└── acceptance/
    ├── paired-quality/SKILL.md          # interpret comparable measured quality
    ├── repair-preservation/SKILL.md     # review predeclared repairs and regressions
    └── shortcut-review/SKILL.md         # optional independent, evidence-bound critic
```

Search has subslots because parent selection, task sampling, admission, and
continuation are independent axes. A flat choice between "GEPA" and "repair"
would falsely make compatible choices mutually exclusive. A small deterministic
policy needs only a short protocol skill, not a separate agent or model call.

The lifecycle skill replaces the cross-stage invariant portion of `optimize`;
it does not duplicate all strategy instructions. Recipes are configuration data
under a proposed `configs/optimization_recipes/`, with characteristic names such
as `coverage-reflection.yaml` and `archive-source-search.yaml`. There is no second
paper-named skill tree and no method-name dispatcher inside lifecycle control.

### Concrete search semantics and implementation status

| Characteristic | Decision rule | Current support / additional work |
| --- | --- | --- |
| `best-incumbent` | Use the best eligible fully measured incumbent, with explicit deterministic ties. | Existing scores permit selection; add a dedicated controller policy if offered as a strict guarantee. Agent choice alone does not enforce it. |
| `example-coverage` | Preserve complementary task winners and sample parents by task coverage. | Existing GEPA-backed coverage helpers and task matrix. Not a quality-cost Pareto archive. |
| `archive-guided` | Agent chooses an eligible evaluated parent using authorized historical implementations, results, and hypotheses. | Existing run-local population/evidence tools; cross-run retrieval requires a separately scoped projection. |
| `tree-expansion` | Select and extend a measured parent/child tree using the bound tree policy. | Existing AFlow adapter; generic agent-stage expansion needs a step adapter, not a new label on coverage search. |
| `complete`, `seeded-shuffle`, `epoch-shuffle` | Use the declared complete envelope or reproducible ordered task occurrences. | Existing features; keep RNG continuity, repeated occurrences, and raw scores unchanged. |
| `strict-improvement`, `measured-exploration` | Admit by prescribed paired improvement or retain authorized measured exploration branches. | Existing features. Retention is not a claim of improvement or final promotion. |
| `feedback-only`, `repair-until-pass`, `sequential-repair` | Record checks without mandatory revision, stop on resolved checks within a bound, or execute the complete bounded revision chain and rank its measurements. | Existing revision engine. Preserve its default `feedback-only`: zero allowed revisions under strict repair is not equivalent. None permits silently retrying an unknown external effect. |

`budgeted-local-edit`, the semantic `shortcut-review`, and generalized dependency
feedback are new work; current text rewrite explanations and source-size limits
do not implement them. Every catalog entry declares availability and dependencies.
Missing implementations fail preflight rather than substituting a similar skill.

## 4. Skill contract and attribution

A stable ID is its characteristic path, for example
`search/parent-selection/example-coverage`. The human-facing name may omit the
prefix, but machine identity and duplicate checks use the full ID.

Each Markdown file contains:

1. Name and specific strategy description.
2. Required inputs, observation granularity, state, and authorized operations.
3. Decision procedure and required outputs, including stopping/failure behavior.
4. Controller/backend binding: what code executes or checks the strategy.
5. Composition constraints and evidence visibility.
6. Method sources: paper/project, referenced code revision, relevant mechanism,
   and attribution/license requirements for any adapted content.
7. Implemented scope, deliberate differences, and validation coverage.

For example, `example-coverage` cites GEPA and the exact existing helper revision,
but does not claim full GEPA parity. `archive-guided` cites Meta-Harness for the
historical-source/trajectory search pattern without claiming every Meta-Harness
variant uses the same archive or acceptance policy. Several sources can inform
one strategy; materially different decision rules receive different IDs.

The proposed Python catalog declares phase, search subslot when relevant,
compatible artifact/backend kinds, required evidence/tools, and feature bindings.
It resolves explicitly packaged resources only. Markdown cannot register Python
imports, execute scripts, grant tools, install dependencies, or enable a backend.
Start with self-contained text, as today; resource-bearing skills would need a
separate resource manifest and digest contract.

## 5. Mapping the existing methods

These are decomposition targets, not current user-selectable replacements.
Method aliases may remain as user-facing recipe names; their implementation
provenance and historical meaning must remain explicit.

| Method / present route | Diagnosis | Mutation | Search | In-loop acceptance / migration caveat |
| --- | --- | --- | --- | --- |
| GEPA-style agent workflow | `trajectory-reflection` | `full-rewrite` on the selected text slot | `example-coverage` + `epoch-shuffle` + `strict-improvement`; optional existing lineage merge stays a code feature | `paired-quality`, optionally configured repair/preservation. Preserve same-batch screening and complete selection measurements. |
| Basic Meta-Harness | `success-failure-contrast` when matching evidence exists; otherwise `trajectory-reflection` | `source-patch`, including full allowed-file replacements | `archive-guided`; complete-envelope or ordered task policy explicitly chosen | `paired-quality`; generic agent workflow can additionally use measured exploration and repair checks. Those additions are a new recipe, not silent parity with the basic loop. |
| TextGrad | `dependency-feedback` | Actual TGD update of the declared text variable | Method-owned update/validation rule, not automatically GEPA coverage | Preserve actual forward/backward feedback and validation rollback. Current bridge has one shared harness variable; a general multi-node graph is additional work. Ordinary critic rewriting is not equivalent. |
| Current SkillOpt bridge | `success-failure-contrast` / actual upstream analyst | `full-rewrite` | Existing upstream validation/keep-best loop | Existing bridge disables slow update and uses full rewrites. `budgeted-local-edit` and separately tested consolidation are extensions, not already implemented SkillOpt behavior. |
| AFlow | Observed workflow errors and prior modification experience | `workflow-edit` within the supported configuration surface | `tree-expansion` with the bound official implementation | The current Diana bridge permits limited configuration fields, not arbitrary topology. Preserve actual execution identity and upstream selection; no replacement with an agent's guess. |
| Diagnosed SFT/GRPO (later scope) | Authorized trajectory diagnosis | `authorized-training` | Existing caller-authorized model recipes and model-search policy | Preserve current routes while the five harness methods migrate. New model-stage bindings are outside this milestone; no arbitrary training commands or automatic interrupted-training resume. |

The five adapters remain under `text_opt_methods/`; SFT/GRPO semantics remain
under `model_opt_methods/`. Skills explain agent decisions; executable algorithms
stay with their current owners. A workflow controller can share single-step
operators after their interfaces are extracted. It must not invoke an entire
SkillOpt training loop inside a GEPA reflection step and call that composition.

`optimize_anything` remains the existing GEPA-backed API path, not a new search
strategy skill or proof that every artifact/backend combination is supported.
ComBEE's existing reflection batching also remains code-owned; it is not another
parent-selection strategy.

### Two example compositions

An `archive-source-search` recipe selects authorized history-guided parents,
analyzes traces, edits source, and asks the existing runner to measure. It may
reuse evidence and selection ideas without exposing protected data.

A later `coverage-budgeted-text-edit` recipe combines `example-coverage` with
`budgeted-local-edit`. It is unavailable until the single-step editor and its
hard limits exist. Compatibility requires the same editable slot, task identities,
paired measurements, and preserved GEPA coverage state; loading two Markdown
files alone does not satisfy that contract.

## 6. Lifecycle-bound loading

### Configuration and preflight

The following is a proposed fragment, NOT accepted by today's parser. Add an
explicit schema/configuration-identity version when it is implemented. Ordinary
task, model, executor, and resource settings remain caller-owned and are omitted.

```yaml
skill_bindings:
  diagnosis: trajectory-reflection
  mutation: full-rewrite
  search:
    parent_selection: example-coverage
    task_selection: epoch-shuffle
    admission: strict-improvement
    continuation: repair-until-pass
  acceptance: repair-preservation
```

This example describes a single-choice recipe. Compile it to full catalog IDs
and one frozen binding. The bindings select
instruction strategies; existing `strategies`/revision/scoring settings remain
the executable policy authority. Validate them together: conflicting coverage,
sampler, admission, revision, output-check, or artifact requirements fail before
session construction or evaluation. Do not maintain two independently mutable
copies of these settings. A named recipe expands once to the same resolved
records; combining a preset and conflicting explicit values is an error.

For multiple authorized `strategies.choices`, proposed `skill_bindings.choices`
maps every declared strategy ID to a complete binding with the same four blocks.
Reject unknown or missing choice IDs, conflicting common/choice declarations,
and any choice whose requirements fail preflight. Freeze the complete allowed
choice-to-binding map in the run identity. The controller owns and journals the
active choice; an authorized strategy switch selects its already frozen binding,
not new skill content or newly supplied policy. In particular, a switch from
coverage/strict admission to agent/exploration must select compatible guidance.
Until multi-choice dispatch is implemented, staged mode must reject such recipes
explicitly rather than using a stale single binding.

`lifecycle` is always loaded. Outer-campaign planning binds
`planning/capability-guided` separately; a fixed workflow does not automatically
acquire planning authority. Unsupported stage skills on the model or native
adapter route fail explicitly; no silent fallback to today's fixed bundles.

### Dispatch protocol

1. The existing controller establishes the next legal operation from committed
   state, not from an agent's asserted phase. Bootstrap/baseline measurement is
   controller-owned and occurs once per declared receipt contract.
   A preconstructed merge proceeds to measurement without a fresh diagnosis or
   proposal; perfect-batch skips and exhausted-budget states retain their
   existing explicit transitions.
2. Select the skill for that operation: search selection, diagnosis, mutation,
   acceptance analysis, or search decision. Search may run several times per
   iteration, with only the relevant subslot guidance.
3. Build a bounded context containing the parent/candidate IDs and digests,
   authorized evidence references, pending comparison, frozen checks, active
   feature binding, and remaining budget. Use explicit state/evidence projections,
   not the entire private history or a duplicated authority database.
4. Dispatch common lifecycle guidance plus the selected stage bundle(s).
   A programmatic stage executes its bound Python policy without paying for an
   otherwise unnecessary model session.
5. Validate the typed output and legal controller action. Only controller tools
   can create artifacts, invoke measurements/training, or change eligibility.
6. Journal the result and advance or revise using existing state and receipts.
   An agent cannot finish an unevaluated candidate or declare a measurement passed.

For example: search selection binds the ordered parent/batch/component; diagnosis
returns a recorded hypothesis and pre-proposal checks; mutation returns a
materialized candidate; acceptance receives actual authorized observations;
search admission follows the frozen executable policy.

Do not make lifecycle scoping cosmetic. A skill binding does not create new
permissions, and removing text from an instruction list cannot erase prior
messages from a conversation. For the first staged implementation, use fresh
phase-scoped model sessions with explicit controller handoffs, reusing the
existing session transport and controller state. Do not introduce one persistent
agent/process per stage. Existing static mode remains an explicit, separately
identified mode during rollout, never presented as phase isolation.

The controller intersects tool grants with the phase and existing permissions.
Forbidden transitions are rejected again by Python guards. Read projections must
also be scoped; a full-state read must not reveal otherwise hidden evidence.
Changing phases cannot reset tool/model budgets, resample tasks, change an
outstanding candidate, overwrite checks, or add authority. Runtime input/output
token accounting includes stage handoffs; cap stage sessions and no-progress
transitions and report their overhead.

Pi and bounded-chat both need phase dispatch through their existing `skills=`
port. Neither should discover skills from a home directory, source candidate,
download, or target-agent installation. Native non-agent adapters need explicit
single-step integration before they can participate; their existing full-loop
entry points remain operational and unchanged until that migration is validated.

### Records and recovery

Before a stage dispatch, record its operation identity, phase/subslot, active
strategy ID, frozen binding-map digest, ordered skill IDs/content hashes, context
digest, tool-contract digest,
parent/candidate references, pending comparison, and remaining-budget snapshot.
Afterward record the result and committed controller transition. Reuse the
existing journals/checkpoints rather than adding another history store.

Recover committed tool effects only from verified owner receipts. A crash after
measurement but before a stage handoff must not repeat the measurement. A pending
uncertain external effect blocks redispatch until the existing owner can reconcile
it. Editing the frozen allowed binding map, guidance, tools, or controller
semantics refuses continuation under the old identity. Choosing another already
authorized binding is a journaled controller transition, not an identity edit.
Historical records stay readable; active old
runs remain on their original implementation. No digest rewriting, compatibility
shim, or relabeling old runs as staged runs.

Workflow stage recovery can extend the existing recovery contract. This does not
authorize adding automatic training/model-session resume: keep its current
stop-and-reconcile behavior until a separate implementation proves that path.

## 7. Implementation plan and commit boundaries

Each step must preserve a working, explicitly identified route. This PR only
delivers the design; the commits below describe the follow-up implementation.

| Commit | Change and owning code | Required acceptance |
| --- | --- | --- |
| 0. Baseline and capability ledger | Record all five methods' entry paths, artifact kinds, upstream versions, algorithm semantics, recovery support, and current test evidence. Freeze the single-problem protocol and budgets. | Same-name native and agent variants are distinguished; missing Diana bindings and real-run evidence are explicit. |
| 1. Catalog and resources | Add typed strategy declarations in `skills/`, source/scope sections, deterministic packaged loading; extract common and harness strategy guidance while preserving existing model-training routes. | Unknown/duplicate/path-traversal IDs rejected; exact content hashes; clean installed wheel contains every declared file; no ambient discovery. |
| 2. Recipe binding | Extend `workflows/fixed/config.py` and composition; resolve full skill IDs against existing features, revision/scoring, artifacts, providers, and stage support. | Parse/preflight without external effects; reject unsupported or contradictory combinations; normalized binding included in run identity. No unsupported strategy represented as available. |
| 3. Workflow phase dispatch | Add operation-to-stage dispatch around existing diagnosis/mutation/acceptance/search collaborators and session transport; preserve canonical controller state. | Constructed source and numeric/classification workflows execute legal phases, use the selected skill hashes, retain comparison scope, and refuse prohibited tools and evidence reads. Bound stage/model/tool overhead and zero-progress loops. |
| 4. Workflow recovery and runtime qualification | Extend `lifecycle/continuation.py`, stage journal records, Pi and bounded-chat bindings; retire old current-source resource IDs and imports in one migration. | Interrupt before/after tools, measurement receipt, result delivery, and handoff; resume with no duplicated committed effects or budget resets. Reject changed skills/bindings; preserve unresolved effects. Installed runtime tests cover both transports using controlled endpoints. |
| 5. GEPA / Meta-Harness recipes | Publish coverage-reflection and archive-source recipes over available workflow features, keeping algorithm/pin provenance. Align the separate named routes only through tested step adapters. | Deterministic probes verify coverage vs archive behavior, exact ordered occurrences, paired admission, failed/no-submission distinctions, revisions, merge constraints, and separate protected promotion. Preserve the original complete-loop route until migration acceptance. |
| 6. Remaining text methods | Extract actual one-step TextGrad and SkillOpt operations and bind them to real Diana target outputs and feedback. | Preserve graph/backward/TGD and positive/negative analyst/rewrite/keep-best semantics. No substitute direct-LLM rollout, nested whole loops, or fictitious skill-package support. |
| 7. AFlow and target adapters | Extract the official AFlow tree/experience steps over qualified configuration fields; complete native fixed-model OpenCode integration alongside Pi/DeepSeek. | Verify actual field consumption and artifact loading; preserve measured tree state and source restrictions; reject unsupported topology and resume. No checkpoint/GPU training path required for OpenCode harness optimization. |
| 8. Joint engineering and effectiveness acceptance | Qualify the final candidate and repeat full single-problem optimization runs through Diana on the prescribed method/target matrix. | Five methods pass engineering and real-loop checks; each of the three target harnesses has a confirmed improvement path and at least two mechanisms qualify before new adoption. Negative methods remain experimental; see the companion plan. |

New local-edit limits, shortcut critics/pruning, adaptive task selection,
quality-cost archives, and online memory/test-time protocols are separate features.
Do not smuggle them into a skill path migration. Add them only with an executable
contract and its own focused comparisons. No A800/model/benchmark is hardcoded
into the component APIs; the initial experimental recipe freezes one ALE problem
and its model/environment explicitly.

## 8. Verification and review gates

This documentation PR requires relative-link, proposed-example syntax, whitespace,
and contract-consistency checks; it does not establish runtime or research success.
Follow-up code delivery follows `AGENTS.md` and `docs/development/README.md` with actual focused
tests, applicable full profile, lint/format, and fresh wheel/runtime checks.

The implementation must demonstrate:

- Different stage bindings actually change the supplied bundle, not just labels
  in logs. Same selected strategy retains its declared algorithm and permissions.
- A proposed unmeasured candidate resumes at measurement; a measured outstanding
  repair resumes at revision; a scheduled merge is not rewritten as reflection.
  Strategy changes at an authorized repair boundary retain the original parent,
  batch, checks, and component scope, and never reset the shared sampler/frontier.
- Coverage/strict admission, archive/exploration, repair continuation, and tree
  expansion remain distinguishable rather than being prompt-only claims.
- Unresolved checks under `feedback-only` retain ordinary admission semantics;
  strict repair with zero revisions still rejects unresolved checks. Neither
  silently substitutes for the other when compiling defaults or resuming.
- Adversarial source/tool text cannot activate another skill, expose selection
  raw evidence or protected data, or request arbitrary model/GPU/runtime changes.
- Rejected artifacts and failed stages remain durable; unknown is not zero.
- A model-authored acceptance critique is not evaluation truth. Repairs use
  predeclared checks; the original controller alone makes final promotion.
- Source, configuration, and model routes either qualify their supported bindings
  or reject them clearly. No assumption that a generic file payload is a working
  target skill/memory/tool integration.

The implementation/research milestone in issue #80 includes real Diana-backed
effectiveness experiments after engineering qualification. This documentation PR
only specifies them and supplies no execution or improvement evidence. Use the
same initial artifact, fixed problem, execution models, visible feedback, and
explicit total-cost accounting, followed by independent private-seed evaluation.
The [adoption plan](five-method-adoption-plan.md) distinguishes refactor preservation
from improvement over an unchanged target, freezes candidates before final
evaluation, and defines the gate for admitting additional methods. Cross-problem
generalization is explicitly next-phase work, not a first-round gate.
A static-versus-staged comparison changes
model-facing context and call structure; it cannot claim stochastic/numeric
parity merely because deterministic controller rules are preserved.

Related work: issue [#17](https://example.invalid/private-reference)
and merged PR [#19](https://example.invalid/private-reference)
established the agent/target distinction and composable features. This proposal
extends their resource selection/loading, not their completed implementation
claims, and does not close the broader issue.

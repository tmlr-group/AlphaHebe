# AlphaHebe artifact-search architecture

> Historical AlphaApollo integration design, retained from source commit
> `4709ef52b34a21cd57ec50c7669e787bd0ea56e3`. Apollo package paths below are not
> standalone installation instructions. Current ownership is documented in
> [the integration guide](../guides/integration.md) and [module map](../../alphahebe/README.md).

AlphaHebe and AlphaApollo are independent modules. AlphaHebe owns the
provider-neutral candidate lifecycle; AlphaApollo owns executable Workflow schemas,
environments, model calls, and execution. The only package allowed to import both is
`alphaapollo.applications.optimization`, a replaceable composition layer.

```text
alphahebe/
  _internal/
    immutable.py   private immutable containers shared across domains
  artifacts/
    payload.py      complete provider-native bytes plus codec/schema identity
    version.py      artifact identity, lineage, and mutation records shared by kinds
    prompt/
      model.py       prompt-slot identity
      proposal.py    prompt patch and candidate proposal
      materialize.py provider-owned prompt materialization port
    workflow/
      proposal.py    provider-neutral Workflow candidate proposal
      materialize.py provider-owned Workflow validation and materialization port
    tool/             reserved owner; no Python API until a versioned tool lifecycle exists
  control/
    recording.py   durable execution recording through the public run repository
    ...            bounded proposal, materialization, comparison, and promotion policy
  evidence/        immutable search feedback and execution evidence crossing control boundaries
  integrations/
    contracts.py   target-owned materializer and executor composition contracts
    source.py      pinned source-tree loading, isolated mutation, and export
  text_opt_methods/ concrete text/source search methods and upstream bridges
  model_opt_methods/ model-weight objective/data/update policies
  backends/         optional training-framework execution
  workflows/        fixed recipes and adaptive improvement composition
  improvement_service/ application operations over the authoritative run owners
  runs/
    records.py     proposal, execution, decision, run, checkpoint, and reproduction records
    repository.py  public transactional repository API
    operations.py  redacted inspection, portable export, and linked replay
    _storage/      private SQLite and content-addressed blob implementation
  search/
    compute.py      artifact-neutral compute budgets and accounting
    trials.py       artifact-neutral bounded trial contract
    prompt/         prompt-specific metering, sampling, scoring, identity, and recipe runner
    workflow/       reserved owner for future shared Workflow-search runtime
    tool/           reserved owner for future shared tool-search runtime

alphaapollo/
  learning/        model-weight learning only
  workflows/       executable Workflow schemas and validation
  applications/
    optimization/
      adapters/
        prompt.py   prompt projection plus Workflow-backed prompt sampling
        workflow/   durable Workflow codec, mutation policy, and evidence collection
      config.py     application bindings for public search and protected promotion
      main.py       composition root
```

No module under `alphahebe` imports AlphaApollo. AlphaApollo core does not import
AlphaHebe. Another agent system can integrate through a target-owned structured codec
or source-workspace policy and evidence collector without adopting AlphaApollo types.
See [`durable_runs.md`](durable_runs.md) for lifecycle, retention, and replay details.

## Vocabulary

`evidence` replaces the old `evaluation` package name. The records here describe what
an external run observed; they neither own an evaluator nor define a benchmark.
`assessment` would imply that AlphaHebe itself judges candidates, while `scoring`
would exclude status, cost, provenance, and trajectory references. Legitimate
provider concepts such as an `evaluator_id` keep their precise names.

`control` replaces the old `optimization` package because it owns the fixed candidate
lifecycle rather than an optimization algorithm. `methods` replaces `optimizers` so
`control` and concrete algorithms cannot be mistaken for parallel implementations of
the same responsibility.

The old `text_opt` bucket is split by responsibility. GEPA, TextGrad, SkillOpt,
OptimizeAnything, and AFlow live under `methods`. Artifact-neutral budgets and trial
contracts live under `search`; facilities whose signatures or persisted identity refer
to prompts live under `search.prompt`. Workflow and future tool search can reuse
`artifacts`, `search`, `control`, `evidence`, and compatible `methods` without depending
on a prompt-specific runtime.

Artifact kinds group records by the question they answer: `model.py` defines what
identifies a target, `proposal.py` defines what a method wants to change, and
`materialize.py` defines how a provider validates and commits that proposal. Workflow
has no AlphaHebe-owned model because its executable representation remains provider-owned;
an empty model module would imply authority AlphaHebe does not have. Tool artifacts remain
represented only by a documented namespace until the repository defines an independently
versioned tool artifact and its materialization semantics.

## Authority boundary

Search methods see only `SearchTrialFeedback`: candidate identity, artifact digest,
score, bounded cost, and explicitly public diagnostics. Final comparison uses
`ExecutionEvidence` supplied by a separately injected `EvidenceCollector`. A method's
best candidate is a proposal, never a promotion decision.

The AlphaApollo application currently supports `prompt` and `workflow` artifacts.
AlphaApollo has tool specifications and grants, but no independent versioned tool
artifact with materialization semantics; a placeholder tool adapter would therefore
claim an unsupported lifecycle and is intentionally absent.

## Method placement

- GEPA, TextGrad, and SkillOpt use artifact-neutral budgets from `search` and
  prompt-specific runtime contracts from `search.prompt`, while remaining concrete
  methods under `alphahebe.optimization.methods.text`.
- AFlow remains under `text_opt_methods.aflow`: it is a Workflow search method that consumes
  `search.trials` and provider-owned materialization. `search.workflow` is reserved for
  shared Workflow-specific runtime behavior, not for concrete algorithms.
- OptimizeAnything lives under `workflows.optimize_anything` as an artifact-to-text frontend. It
  records both the frontend and selected engine and does not own a second candidate
  lifecycle.
- AFlow's provider-neutral source loading and search mechanics live under
  `alphahebe.optimization.methods.text.aflow`; AlphaApollo-specific Workflow conversion and execution
  remain in the application adapter.
- The application composition root injects a capability-checked optimizer resolver into
  configured prompt search. The generic `search` package never imports concrete methods.
  OptimizeAnything is selected through its explicit frontend request rather than the
  incompatible `optimize_text(...)` method registry contract.

Supported `alphahebe.optimization.methods.text` imports retain exact canonical objects for existing
callers and historical class deserialization. Internal callers use the canonical
owners; forwarding modules do not contain algorithm implementations.

## Historical migration map

The following table records the earlier #626 migration. Issue #69 subsequently
moved concrete methods from `alphahebe.optimization.methods.text` to `alphahebe.optimization.methods.text`
and the OptimizeAnything frontend to `alphahebe.workflows.optimize_anything`, as
described above. Those supported intermediate paths remain exact-object exports.
The earlier ambiguous paths in this table were removed during #626:

| Old path | Canonical path |
| --- | --- |
| `alphahebe.evaluation` | `alphahebe.optimization.evidence` |
| `alphahebe.optimization` | `alphahebe.optimization.lifecycle` |
| `alphahebe.optimization.methods.agents` | `alphahebe.optimization.methods.text` |
| `alphahebe.text_opt` | `alphahebe.optimization.lifecycle.contracts` for prompt runtime; `alphahebe.optimization.methods.text` for algorithms |
| `alphahebe.prompt_search.*` | `alphahebe.optimization.lifecycle.contracts.*` |
| `alphahebe.orchestration.budget` | `alphahebe.optimization.lifecycle.budget` |
| `alphahebe.prompt_search.compute` | `alphahebe.optimization.lifecycle.budget`; prompt metering wrappers move to `alphahebe.optimization.lifecycle._internal.prompt_metering` |
| `alphahebe.artifacts.contracts` | `alphahebe.artifacts.version` |
| prompt artifact records in `alphahebe.optimization.lifecycle.contracts.control` | `alphahebe.artifacts.prompt` |
| Workflow artifact records in `alphahebe.optimization.lifecycle.contracts.control` | `alphahebe.artifacts.workflow` |
| bounded trial records in `alphahebe.optimization.lifecycle.contracts.control` | `alphahebe.optimization.lifecycle.contracts.trials` |
| `alphahebe.orchestration.run_identity` | `alphahebe.optimization.lifecycle.run_identity` |
| `alphahebe.ports.sampling` | `alphahebe.optimization.lifecycle.contracts.prompt` |
| `alphaapollo.learning.text_opt.optimizers.*` | `alphahebe.optimization.methods.text.*` |
| `alphaapollo.learning.text_opt.*` runtime contracts | `alphahebe.optimization.lifecycle.contracts.*` |
| `CandidateProposal` | `PromptCandidateProposal` |
| `OptimizationResult` | `PromptOptimizationResult` |
| `PromptPatch.operator` | `PromptPatch.method_id` |
| `AlphaHebeConfig.run_config` | `AlphaHebeConfig.search.run_config` |
| `alphahebe.integration` | `alphahebe.integrations.contracts` |
| `alphahebe.structured` | `alphahebe.artifacts.structured` |
| `alphahebe.source` | `alphahebe.integrations.source` |
| `alphahebe.lifecycle` | `alphahebe.runs.records` |
| `alphahebe.repository` | `alphahebe.runs.repository` |
| `alphahebe._repository` | `alphahebe.runs._storage` |
| `alphahebe.runs` module | `alphahebe.runs` package; operations live in `runs.operations` |
| `alphahebe.optimization.lifecycle.history` | `alphahebe.optimization.lifecycle.evaluation.recording` |

All repository callers were updated atomically. These paths have no compatibility
modules; the package root and domain `__init__.py` files remain the intentional public
symbol facades.

Persisted method runs use `alphahebe_run_manifest.json`. State produced under an old
identity fails closed and must be explicitly migrated or restarted. New audit records
identify their schemas as `alphahebe.prompt-control.v4` or
`alphahebe.workflow-control.v3`; records using earlier or temporary reasoning-module
identifiers from earlier PR revisions are not silently treated as the new schema.

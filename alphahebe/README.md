# AlphaHebe module map

The independent runtime integration is described in [the root README](../README.md)
and [provider integration](../docs/guides/integration.md). Ordinary optimization and
Diana evaluation require no AlphaApollo package. Diana is an optional installed
provider; the separately configured Apollo-native training integration is optional.

See the [canonical ownership and compatibility map](../docs/architecture/ownership.md),
[installation profiles](../INSTALL.md) and [test map](../tests/README.md) for the
current source, installed-resource and acceptance boundaries.

## Module map

- `_internal/immutable.py`: private immutable containers shared across AlphaHebe domains.
- `artifacts/version.py`: provider-neutral artifact identity, lineage, and mutation records.
- `artifacts/prompt/`: prompt target model, mutation proposal, and materialization port.
- `artifacts/workflow/`: Workflow proposal and provider-owned materialization port.
- `artifacts/tool/`: documented placeholder for a future versioned tool lifecycle.
- `control/`: fixed proposal, materialization, comparison, promotion, and durable
  evidence-recording lifecycle.
- `evidence/`: immutable search feedback and complete execution evidence.
- `experiments/`: frozen baseline-experiment specifications and the unified
  none/SFT/GRPO/GEPA/Meta-Harness arm runner behind `scripts/run_baseline.py`.
- `evidence/diagnosis.py`: evidence-linked observations and testable search hypotheses.
- `optimizer/`: provider-neutral Agent sessions, bounded tools, and candidate search state.
- `optimizer/diagnosis.py`, `mutation.py`, `acceptance.py`, `search.py`: the four
  optimization responsibilities; see [interfaces and shared infrastructure](../docs/architecture/optimization-modules.md).
- `optimizer/recovery.py`: tool/measurement receipt replay and runtime-context continuation;
  see [recovery contracts](optimizer/README.md).
- `skills/`: packaged feature-driven optimization, diagnosis and model-training instructions.
- `integrations/pi/`: pinned Pi SDK bridge; no ambient tools or project discovery.
- `integrations/pi/target.py`: declarative target stages and trusted answer submission,
  separated from optimizer Skills and context.
- `integrations/diana/pi_target.py`: fixed-runtime target execution, durable stage
  evidence and CAS-bound training feedback through Diana.
- `integrations/configuration_search.py`: JSON proposal view over existing bounded
  configuration artifacts, without inventing a source-tree revision.
- `improvement_service/api.py`: versioned lazy application operations over the
  existing job, history, workflow and optional training owners; no second state store.
- `control/improvement/`: provider-neutral observations, capabilities, plans,
  serialization, bounded tool admission and durable campaign accounting.
- `workflows/improvement.py`, `campaign.py`: decision orchestration and actual
  numeric adaptive composition. `workflows/jobs.py` and `adaptive.py` use the
  existing run repository for durable owned jobs and measured outcomes.
- `improver/`: explicit historical leaf aliases only; constructed fixtures live in
  `examples/workflows/fixtures.py`, outside the product package;
  canonical runtime ownership is control/workflows/search.
- `integrations/codex_loopback.py`: OpenAI-compatible loopback serving
  GPT-5.6 (default reasoning effort xhigh) over the locally authenticated
  Codex account.
- `integrations/improver_pi/`: Pi as the improver runtime — restricted-tool
  extension template and the disposable Podman session runner reusing the
  pinned Diana native-harness image.
- `integrations/contracts.py`: provider-neutral materializer/executor composition contracts.
- `model_opt_methods/dpo/`: sigmoid objective, causal pair/mask semantics and
  preference/reference identity. These method semantics allocate no verl trainer.
- `model_opt_methods/sft/`: complete-trajectory selection and immutable selection manifests.
- `model_opt_methods/grpo/`: per-episode advantages and strict training-boundary evidence.
- `backends/verl/`: optional SFT/DPO/GRPO execution, native trainer/data adapters,
  process jobs, HF rollout, checkpoint publication and pinned-source admission.
  Historical `integrations/verl/` leaves remain exact aliases; the supported
  `integrations.verl.configs` resource package is retained.
- `integrations/diana/training/`: the explicitly selected Diana collector and
  native/OpenCode sampling bridges. Their execution and scoring remain Diana-owned.
- `backends/megatron/`: independent pretraining registries, model builders
  and checkpoint converters. Historical `integrations.megatron` exports retain
  exact class/registry identities and CLI forwarding. It has no verl or Apollo dependency.
- `artifacts/structured.py`: bounded mutation shared by serialized and typed
  target-owned codecs.
- `integrations/source.py`: revision-pinned, isolated source-tree mutation and export.
- `text_opt_methods/`: concrete TextGrad, GEPA/ComBEE, SkillOpt, MetaHarness, and AFlow
  algorithms. Supported `methods/` imports forward to these same objects.
- `workflows/optimize_anything.py`: cross-artifact OptimizeAnything composition over
  a selected engine and the caller's trial authority.
- `workflows/fixed/`: declarative fixed-pipeline configuration, composition and
  execution. Historical `pipeline` leaves preserve exact module identity and CLI
  forwarding; factory references keep their declared names and measured source bytes.
- `_internal/bindings.py`: private callable resolution and source identity shared
  by fixed workflows and integration replay.
- `integrations/pi/target_identity.py`: Pi target-model identity without importing
  fixed workflows or Diana.
- `runs/records.py`: proposal, execution, promotion, run, checkpoint, and
  reproducibility records.
- `runs/repository.py`: the public transactional repository API.
- `runs/_storage/`: private SQLite and content-addressed blob implementation.
- `runs/operations.py`: redacted inspection, portable export, and linked replay.
- `runs/agent_events.py`: controller-owned, append-only optimizer event traces.
- `runs/optimizer_checkpoint.py`: atomic private tool receipts and model-context checkpoints.
- `search/`: artifact-neutral model transport, compute budgets, and bounded trial
  contracts.
- `search/model/`: existing provider-neutral training requests, results,
  sampling groups; SFT selection lives in `model_opt_methods/sft/` and backend
  implementations remain optional.
- `search/prompt/`: prompt-specific metering, sampling, scoring, identity, and recipe runtime.
- `search/workflow/`: documented owner for future shared Workflow-search runtime; AFlow
  remains a method under `text_opt_methods/aflow`.
- `search/tool/`: documented owner for future shared tool-search runtime.

Diana-specific files under `integrations/diana/`:

- `artifacts.py`: canonical native/serialized agent material and bounded mutation.
- `source.py`: existing source materialization connected to controller and executor ports.
- `execution.py`: immutable evaluator envelope, bounded worker lifetime and evidence projection.
- `container_program.py`: Hebe ownership policy for Core Docker execution and resource
  checks, bounded untrusted JSON, and ownership-scoped cleanup.
- `container_program.Dockerfile`: public Python/NumPy/SciPy candidate image recipe.
- `worker.py`: actual Diana Runner invocation and public task projection.
- `benchmarks/`: public ALE feedback and source-submission adapters.
  HLE-Verified, ALE-Bench, EvoX Problems, native EvoX and Circle Packing
  benchmarks/scoring are owned by Diana. `source_submission.py` carries exact
  source and scoped execution ownership; evaluator truth never belongs to it.
- `measurement_observation.py`: projects Diana measurement evidence into Hebe
  development Observations. Judgment contracts, execution and scoring belong to
  `alphadiana.measurement`; see the [measurement-agent guide](../docs/guides/measurement-agent.md).
- `process_harness.py`: trusted JSON-stdio source harness plugin registered with Diana.
- `native.py`: Hebe's lazy adapter to Diana's public native execution port.
- `capture.py`: lazy API-1 native capture reader; Diana owns the wire records,
  while `sampling.py` projects validated native tokens into Hebe training batches.
- `provenance.py`, `pin.json` and `provenance-anchor.json`: imported runtime
  verification against a reviewed source revision and trusted file maps. Installed
  wheels are verified without a nested source checkout; the worker must match the
  invoker's provider and Core identities.
- `replay.py`: strict, new-process linked replay without rewriting old records.

`integrations/openai.py` supplies bounded optimizer-model reflection/proposal calls;
it is not a second agent runtime or evaluator.

The [Learning migration plan](../docs/migrations/learning-migration.md) records source
disposition, interface ownership and the validation boundary for model learning.

Improvement plans, observations, serialization and budget admission live in
`control.improvement`; `workflows.improvement` composes decision turns. Pi
transports use the neutral `search.decision` protocol. Historical `improver`
leaves preserve exact object identity while callers migrate to these owners.

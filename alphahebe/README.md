# AlphaHebe module map

The independent runtime integration is described in [the root README](../README.md)
and [provider integration](../docs/integration.md). No AlphaApollo package is required.

## Module map

- `_internal/immutable.py`: private immutable containers shared across AlphaHebe domains.
- `artifacts/version.py`: provider-neutral artifact identity, lineage, and mutation records.
- `artifacts/prompt/`: prompt target model, mutation proposal, and materialization port.
- `artifacts/workflow/`: Workflow proposal and provider-owned materialization port.
- `artifacts/tool/`: documented placeholder for a future versioned tool lifecycle.
- `control/`: fixed proposal, materialization, comparison, promotion, and durable
  evidence-recording lifecycle.
- `evidence/`: immutable search feedback and complete execution evidence.
- `improver/`: provider-neutral agent-facing observation, capability, plan, and
  job contracts for the improver loop (`contracts.py`), the machine-readable
  record codec (`serialization.py`), the contract-enforcing tool backend with
  journal recovery (`tools.py`), the multi-turn campaign session
  (`session.py`) and the controlled execution fixtures (`fixtures.py`).
- `integrations/codex_loopback.py`: OpenAI-compatible loopback serving
  GPT-5.6 (default reasoning effort xhigh) over the locally authenticated
  Codex account.
- `integrations/improver_pi/`: Pi as the improver runtime — restricted-tool
  extension template and the disposable Podman session runner reusing the
  pinned Diana native-harness image.
- `integrations/contracts.py`: provider-neutral materializer/executor composition contracts.
- `integrations/structured.py`: bounded mutation shared by serialized and typed
  target-owned codecs.
- `integrations/source.py`: revision-pinned, isolated source-tree mutation and export.
- `methods/`: concrete TextGrad, GEPA/ComBEE, SkillOpt, and AFlow methods plus the
  cross-artifact OptimizeAnything frontend under `methods/frontends/`.
- `runs/records.py`: proposal, execution, promotion, run, checkpoint, and
  reproducibility records.
- `runs/repository.py`: the public transactional repository API.
- `runs/_storage/`: private SQLite and content-addressed blob implementation.
- `runs/operations.py`: redacted inspection, portable export, and linked replay.
- `search/`: artifact-neutral model transport, compute budgets, and bounded trial
  contracts.
- `search/prompt/`: prompt-specific metering, sampling, scoring, identity, and recipe runtime.
- `search/workflow/`: documented owner for future shared Workflow-search runtime; AFlow
  remains a method under `methods/aflow`.
- `search/tool/`: documented owner for future shared tool-search runtime.

Diana-specific files under `integrations/diana/`:

- `artifacts.py`: canonical native/serialized agent material and bounded mutation.
- `source.py`: existing source materialization connected to controller and executor ports.
- `execution.py`: immutable evaluator envelope, bounded worker lifetime and evidence projection.
- `worker.py`: actual Diana Runner invocation and public task projection.
- `benchmarks/`: evaluator-owned HLE-Verified, ALE-Bench, and SkyDiscover/EvoX
  benchmark/scorer plugins loaded through `EvaluationEnvelope.imports`.
- `process_harness.py`: trusted JSON-stdio source harness plugin registered with Diana.
- `provenance.py` and `pin.json`: imported runtime verification and installed-code identity.
- `replay.py`: strict, new-process linked replay without rewriting old records.

`integrations/openai.py` supplies bounded optimizer-model reflection/proposal calls;
it is not a second agent runtime or evaluator.

# Provider boundary and reproducibility

```text
AlphaHebe method → bounded artifact mutation → AlphaDiana Runner → native scorer
       ↑                    │                         │
 public search feedback     └── versions / CAS        └── private raw evidence
                                                        ↓
                               independent promotion → selected version / history
```

Hebe's `artifacts`, `search`, `text_opt_methods`, `model_opt_methods`, `control`,
`evidence` and `runs` are provider-neutral. Diana-specific imports live at integration boundaries
(`integrations/diana`, and `integrations/improver_pi` for the improver's Pi
runtime, which uses Diana's versioned public native port). Optimizer-model
reflection/proposal traffic can use `integrations/providers/openai.py`; that transport does
not run target agents or replace Diana's evaluator.

## Configuration-based targets

`DianaAgentConfigCodec` loads a native `ExperimentConfig`, an agent mapping, or a
YAML/JSON file into the same canonical material:

```yaml
name: direct_llm
version: immutable-model-deployment-id
config:
  model: deployed-model-name
  api_base: https://your-endpoint.example/v1
  system_prompt: Solve the task.
  temperature: 0
```

Native input contributes only agent name/version/config. Benchmark, scorer,
credentials and execution output paths are not candidate material. A
`ConfigurationArtifactAdapter` binds explicit `ConfigSelector`s under `config`;
it serves both prompt and Workflow controller ports. Reconstructing every change
from the allowlist is mandatory, not merely checking that a diff mentions an
allowed field. Configuration adapters do not assume AlphaApollo's RunConfig.

The same adapter supplies complete JSON serialization and bounded parsing for
AFlow. Set its `method_id="aflow"`, pass it to `AFlowWorkflowOptimizer`, and bind
the resulting optimizer to `WorkflowOptimizationController` with independent
search and promotion collectors. AFlow never receives evaluator configuration.
Install `.[aflow]` and provide an unmodified official checkout at
`3f457218fc716093fe53f6df8a5d5e6379d66346` via `aflow_root`. To reproduce the offline
upstream smoke, set `ALPHAHEBE_AFLOW_ROOT` to that checkout and run
`python -m pytest tests/integration/diana/optimization/test_aflow.py -q`.

Credentials are referenced by environment-variable **names** in an evaluator-owned
`EvaluationEnvelope.credential_env`, for example `api_key: OPENAI_API_KEY`. A scorer
that calls a separate service uses `EvaluationEnvelope.scorer_credential_env`.
Values are injected into a private launch request and that request is removed on
exit. Missing required credentials fail before a new execution directory is created.
Never put credentials in candidate config or source files. Unknown evaluator
settings fail through Diana's native configuration rather than being ignored. See
[benchmark integrations](benchmarks.md) for the protected HLE judge path.

## Hard-coded/source-based targets

`SourceArtifactAdapter` reuses `SourceWorkspaceMaterializer`: a clean exact Git
revision is loaded into an immutable source tree; only allowlisted string symbols
or whole files can change. Git metadata, evaluator/tests paths, secret-sensitive
files, unsupported modes and invalid Python are refused according to its policy.
The complete retained tree, modes, source revision, parent versions and mutation
digests are persisted, not just a transient checkout path.

`SourceDianaExecutor` exports each version into a new temporary directory. Its
AlphaHebe-owned Diana plugin runs a configured JSON-stdio command. The input is
`{task_id, problem, metadata}`; output must contain `answer`, with optional
`trajectory` and `token_usage`. `{python}` in argv resolves to the current interpreter.
The command and source policy are part of the execution identity.

This plugin is explicitly for **trusted local code**. It refuses an unsupported
requested sandbox rather than ignoring it. Process-group termination and workspace
cleanup handle ordinary failures but do not confine malicious code, prevent network
access, or defeat a process deliberately escaping its group. Untrusted generated
programs require a separately reviewed Diana sandbox/harness integration.

## Evaluation and evidence

### Pi workspace submissions for official ALE-Bench

For a standalone Pi Podman solver that writes `solution.cpp`, set
`workspace_output_file: solution.cpp` in its agent config. When composing a
baseline or optimization recipe, Hebe explicitly binds
`scorer_config.submission_source: workspace` before recording the evaluation
identity. Response-based recipes are unchanged. If you construct an
`EvaluationEnvelope` yourself, set the workspace source explicitly; a frozen
envelope is never rewritten at dispatch.

The current Diana pin includes the file-capable scorer from
[AlphaDiana PR #327](https://example.invalid/private-reference).
Use a matching Pi image and explicitly instruct the solver to write
`solution.cpp`: file capture in this Diana version does not change the solver
prompt. Before official measurements, verify that the exact configuration
writes that file. The pin update does not publish or qualify a Pi image.

### Explicit untimed diagnostic runs

Programmatic Diana bindings accept `EvaluationEnvelope(timeout_seconds=None)`
to omit the outer worker deadline. An explicit finite per-call `timeout_s`
still wins; when both limits are finite, the earlier limit applies. Existing
bindings retain their 120-second default. Native Pi evaluation additionally
requires `agent.config.timeout: null` to omit its own solve deadline. Set both
layers deliberately: disabling only one does not disable the other.

This opt-in does not remove turn/token bounds, official verifier limits or
bounded container setup/cleanup. It does not enable untimed native training or
DeepSeek. The ordinary baseline CLI retains its bounded configuration contract;
use the explicit programmatic binding for this diagnostic. An untimed result
has a different execution identity and is not evidence that the same task
passed its former time budget. Preserve failed timed attempts separately.

The worker uses the pinned native `Runner.setup/run/teardown` and native scorer.
It loads the benchmark once, checks safe unique task IDs, fingerprints all resolved
task fields (attachments by content hash), and executes that frozen task list.
The agent receives no `ground_truth`; metadata is allowlisted and attachments are
copied. Scoring still receives the original private task. This is a logical
information-flow boundary between trusted components, not a security boundary
against arbitrary code running as the same OS user.

Empty, failed, incomplete, duplicate or wrong task/sample evidence cannot produce
a passing result. The collector projects only score, success, reported token usage,
wall time and opaque references into AlphaHebe. Raw records and provider diagnostics
remain under the caller's private output root. The public history stores a dataset
digest, not benchmark answers. Unknown model/tool-call costs retain the existing
canonical zero defaults but are explicitly marked **unavailable** in `cost_coverage`;
they are not measured zeros and must not be used as a measured compute-cost objective.

Methods see `SearchTrialFeedback`; final selection uses separate
`ExecutionEvidence` collected by the promotion authority. Search scores, including
an optimizer's reported best, never replace the final gate. Use separate search
and held-out promotion bindings; the offline example demonstrates this composition.

## Replay identity and limitations

The public envelope records the imported Diana pin, Hebe code-content fingerprint,
Python and principal runtime dependency versions, evaluation-config digest, declared
plugin names and their installed top-level package Python-source digests, source
command/policy where applicable, and credential environment
names. Resolved dataset fingerprints are compared by the final gate and replay.
The worker checks the recorded Hebe/plugin identity again before native execution.
Plugin non-code resources and external dependency graphs are not transitively
attested: declare result-affecting resources as fixed evaluation inputs. A
single-file module is fingerprinted by its file content; namespace-only plugins
without a concrete installed entry file are refused.
Mutable external model deployments must have an operator-provided immutable version;
the adapter cannot remotely attest model weights from a deployment name.

Replay requires the original evaluator-owned envelope file and any referenced
credentials/services. It checks exact installed implementation identity and CAS
content, rebuilds the version, and creates a linked execution with independent
evidence. Missing original materials, changed identities or an unavailable provider
are errors, not a request to fall back to a different configuration. Runtime resume
and stochastic numerical equivalence are not promised.

Old AlphaApollo-backed records retain their original codecs and evidence identity.
Generic history can be inspected and portable payloads exported. This independent
Diana replay command does **not** pretend to run an old Apollo Workflow; use the
original provider/version for those records or explicitly create a new migration
run with separate lineage. Do not rewrite their digests in place.

## Provider package lifecycle

The optional `diana` dependency installs AlphaDiana independently. Hebe's wheel
owns only `alphahebe`; Diana's wheel owns `alphadiana` and its packaged resources.
No Diana Gitlink or repository-root checkout is part of normal installation.
The reviewed `integrations/diana/pin.json` and trusted file anchor remain the
execution authority, together with the approved package combination. A version
number or a provider's own commit claim cannot replace that verification.

Use the approved AlphaCore package-combination tool and staged wheels described
in the [installation guide](../../INSTALL.md). For an intentional source
installation, supply a separate clean Diana checkout at the exact approved pin.
A dirty development snapshot requires explicit `source_snapshot` mode and cannot
satisfy protected promotion. Development skills live locally under `.agents/skills/`
as referenced by [AGENTS.md](../../AGENTS.md), not in the Diana runtime package.

For an intentional provider upgrade, review the published source revision, built
wheel, packaged pin, [trusted file anchor](../development/package-provenance.md) and approved
combination together. Rerun independent installation, worker, integration and
replay checks. Old experiment evidence retains its original identity; changed
providers require an explicit new run or the original environment for replay.
No startup operation pulls latest, updates a checkout or edits upstream code.
Preserve any old standalone/submodule checkout containing user work separately;
removing the first-party Gitlink is not permission to discard it. The external
verl's training revision is unchanged; use the
[independent installation guide](verl-installation.md) for its external checkout.

Private repository/artifact access is still required to prepare and run the
hosted installation gate. Report unavailable credentials separately from local
validation; never place tokens in chat, YAML or source.

Native Pi/DeepSeek container source bindings and their replay identity are documented
in [native harness integration](native-harness.md).

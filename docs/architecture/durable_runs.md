# Durable AlphaHebe runs

> Retained source design. Generic durable-record contracts remain applicable;
> Apollo-specific examples require the original provider. For current Diana
> commands and old-record limitations see [the integration guide](../guides/integration.md)
> and [standalone README](../../README.md).

AlphaHebe records optimizer proposals, provider-native artifacts, executions, and
promotion decisions in one `RunRepository`. The default local backend combines a
SQLite transaction log with SHA-256 content-addressed blobs. It is the canonical
history; GEPA, AFlow, SkillOpt, and other method checkpoints are optional linked
state and never replace it.

The public API is `alphahebe.runs`. Lifecycle records live in `runs.records`, the
repository surface in `runs.repository`, user operations in `runs.operations`, and
the SQLite/CAS implementation in private `runs._storage`. Target integrations use the
public API and must not import private storage modules.

## Ownership

AlphaHebe owns lifecycle identity, lineage, idempotency, storage, inspection, and
replay linkage. A target integration owns its native codec, selectors, mutation
policy, validation, runtime binding, environment/tool authority, and execution.
AlphaHebe does not import AlphaApollo, and its public schemas do not contain
`RunConfig`.

The four durable records are:

1. `ProposalAttempt`: every optimizer output, including malformed, stale,
   unauthorized, and unmaterializable output.
2. `ArtifactVersion`: a complete immutable provider-native payload with one or
   more parents and exact codec/schema identity.
3. `TrialExecution`: one version plus an immutable execution envelope and a
   terminal result. Replays create new linked executions.
4. `PromotionDecision`: a protected retain/promote/reject decision over the
   recorded executions.

Protected promotion references are redacted by normal inspection APIs. A process
that must resolve them creates and reopens the repository with the same caller-owned
access token and uses the explicit protected lookup. Only its SHA-256 verifier is
persisted, and a repository created without a protected authority cannot enable one
later. Filesystem access
to the repository directory remains the outer trust boundary. Target integrations
must not put credentials, private evaluator inputs, or secret values in artifact
payloads, public manifests, feedback, or method checkpoints.

The AlphaApollo optimization CLI accepts this authority through the
`ALPHAHEBE_PROTECTED_ACCESS_TOKEN` environment variable. Set it before the first run
that creates a repository if protected references must later be resolved through the
API; the token itself is never written to the repository.

Inspection clients use
`with RunRepository.open_existing_protected(root, access_token=...) as reader:`
to read an existing protected ledger. The reader verifies the stored credential
and opens a private snapshot including committed WAL data. Exiting the context
closes the reader and discards the snapshot.

## Harness integration paths

`BoundedStructuredConfigMaterializer` handles both serialized configuration files
and typed native objects through a target-owned `StructuredConfigCodec`. Selectors
are allowlisted and every mutation verifies a SHA-256 preimage before replacing an
isolated copy. AlphaApollo uses the same boundary through
`AlphaApolloWorkflowMaterializer`, but stores only its complete Workflow JSON;
dataset, runtime, output, and evaluator bindings remain under AlphaApollo.

`SourceWorkspaceMaterializer` reads only a clean Git tree at an exact 40-character
commit, rejects symlinks and unsafe paths, enforces file/byte limits and protected
patterns, and applies allowlisted edits to an in-memory copy. Protected evaluator
and test paths are excluded from the public candidate bundle, while common
secret-bearing paths such as `.env`, private-key files, and `id_rsa` fail closed.
Target integrations may extend both pattern sets. String-symbol edits
target exactly one top-level literal assignment through Python AST locations.
Full-file replacement remains allowlisted and every Python file is syntax checked.
Export requires a new destination outside every detected active Git worktree, so the
materializer cannot write a candidate beneath the user's checkout.
Execution still belongs to a target-supplied least-privilege executor; source
materialization alone does not grant network, tool, evaluator, or secret access.

## Inspection, export, and replay

The AlphaApollo optimization CLI writes its repository under
`<output_directory>/history`. Configure a distinct `run_id` for a new experiment;
when omitted, the CLI derives a stable ID from the recipe bytes so an exact retry
reconciles through the same idempotency keys and a changed result fails closed.

Inspect a run without protected evidence references:

```bash
python -m alphahebe.runs OUTPUT/history inspect RUN_ID
```

Export one version as `manifest.json` plus its provider-native `payload.bin`:

```bash
python -m alphahebe.runs OUTPUT/history export VERSION_ID DESTINATION
```

The Python `prepare_replay` API creates a new pending `TrialExecution` linked by
`replay_of_execution_id`; the target integration then executes the committed
payload and finishes that new record. Original evidence and decisions are never
overwritten.

Each execution reports four guarantees independently:

- artifact rehydration;
- execution rerun availability;
- runtime-checkpoint resume availability;
- numeric equivalence.

External model or service nondeterminism normally leaves numeric equivalence
`unknown`. Missing historical containers, models, repositories, or runtime APIs
must be reported as `blocked`, never silently replaced with current defaults.

## Schema, retention, and recovery

All lifecycle records and the repository have explicit schema versions. Unknown
repository, record, payload, or codec versions fail closed; this first persistent
format has no implicit legacy conversion. A future format change must add an
explicit tested migration before changing these identifiers.

Blob bytes are fsynced and atomically renamed before a database transaction makes
their version visible. A crash may leave an unreachable blob, but never a visible
version with a partially written payload. Pending executions are discoverable, but
reserving the same idempotency key only returns the existing record; it does not
authorize another external dispatch. Its owner must reconcile work that may already
have started. A terminal execution requires an explicit new linked replay for a
rerun. Reusing a key for different inputs is an error. See the
[current Diana retry and replay disposition](../migrations/apollo-455.md#retry-reconciliation-and-linked-reruns)
for the execution boundary; reservation identity alone does not provide exactly-once
external execution or automatic recovery.

Retain every blob reachable from a canonical version. Garbage collection is not
implemented and must not remove reachable history. Method checkpoints record the
repository high-water mark; once later lifecycle events exist, stale checkpoint
lookups fail until the method writes a newly linked checkpoint. Losing a checkpoint
does not make canonical attempts, versions, executions, or decisions unreadable.

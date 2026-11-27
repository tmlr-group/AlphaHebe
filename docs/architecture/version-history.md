# Artifacts, versions and durable history

An `ArtifactPayload` carries complete bytes plus provider, kind, media type,
schema and codec identities. An `ArtifactVersion` links immutable material to its
run and parents. A checkpoint additionally binds content and loading identities;
a mutable directory name alone is not a policy identity.

`RunRepository` owns versions, attempts, evaluations, selections and promotion
records. Artifacts and run records are separate from temporary workspaces and
private evaluator output. A human-readable summary is a projection of this
history, not permission to revise it.

## Evidence and visibility

Evaluation records bind a particular candidate to a frozen evaluator envelope,
task/sample population and execution identity. Search may see only its admitted
feedback. Protected promotion observations must not be copied into reflection.
Valid zero scores, invalid evidence, infrastructure failures and incomplete work
remain distinguishable.

Lineage preserves parents and the artifact actually selected, including when the
baseline wins. Retain failed proposals and unselected checkpoints under their own
identities rather than labeling them as the final deliverable.

## Durability and external effects

Advance journal state only after its write protocol succeeds. Reopen/reconcile
uncertain writes and interrupted external operations against their owning durable
receipts. Worker disappearance, lease release and missing acknowledgment cannot
prove non-execution. Retry decisions must not invent that proof.

Exports publish complete payload/manifest pairs to an unoccupied destination.
Materialization is a checked projection; a custom adapter must round-trip exact
payload identity. Restoration and forks retain explicit relationships rather
than replacing original history.

## Compatibility

Persisted wire identities and implementation identities have different jobs.
Readable history does not imply an optimizer can safely continue under changed
code, provider pins, settings or runtime skills. Retired Python paths are not
recreated through import aliases; historical pickles belong to their original
environment. See the [operations guide](../guides/history-and-recovery.md).

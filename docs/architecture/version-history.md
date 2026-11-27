# Artifacts, versions and history

`ArtifactPayload` contains complete bytes and provider/kind/media/schema/codec
identities. `ArtifactVersion` links immutable material to its run and parents.
Checkpoints bind content and loading identities, not just directory names.

`RunRepository` owns versions, attempts, evaluations, selections and promotions;
temporary workspaces and readable summaries are not alternative history stores.

## Evidence

Evaluations bind a candidate, frozen evaluator, task/sample population and execution
identity. Search sees only admitted feedback; protected promotion data stays out
of reflection. Preserve failures and unselected checkpoints separately from the
selected artifact, including when the baseline wins.

## Durability

Advance journals only after successful writes. Reconcile interrupted operations
against owner receipts: a missing worker or acknowledgement does not prove that
an effect never happened. Exports publish complete payload/manifest pairs to new
destinations; materialization must preserve payload identity. Restores and forks
record relationships without replacing history.

## Compatibility

Readable history does not imply resumability under changed code, providers,
settings or runtime skills. Old pickles require their original environment;
retired Python paths have no forwarding aliases. See [recovery](../guides/history-and-recovery.md).

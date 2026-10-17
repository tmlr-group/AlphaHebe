"""Explicit, audited context-policy recovery; never relax normal resume guards.

The owner verifies execution/code compatibility separately and holds both run
locks. This operation creates new files, leaves originals untouched, and does
not invoke a model, trial, or controller tool. Scientific session fields cannot
change. A caller's proof is retained evidence, not automatic certification.
"""

import copy
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.pi.checkpoint import session_checkpoint
from alphahebe.runs.optimizer_checkpoint import OptimizerCheckpoint, _operation_id
from alphahebe.runs.search_journal import SearchJournal


def migrate_context_checkpoint(
    source: Path,
    destination: Path,
    *,
    expected_identity: dict,
    session_identity: dict,
    compatibility_proof: dict,
) -> dict:
    """Fork controller/Pi state under a declared context-policy-only change.

    ``source`` and ``destination`` are the method journal paths. External run
    identity and measurement receipts remain the composition owner's concern.
    An interrupted operation is not re-executed here; ordinary replay must
    reconcile it after migration. Completed segments retain historical results.
    """
    if not compatibility_proof or not isinstance(compatibility_proof, dict):
        raise ValueError("Explicit compatibility evidence is required")
    old_session = expected_identity["session"]
    allowed = {
        "bridge_sha256",
        "auto_compaction",
        "max_request_bytes",
        "compaction_keep_recent_tokens",
    }
    old_fixed = {k: v for k, v in old_session.items() if k not in allowed}
    new_fixed = {k: v for k, v in session_identity.items() if k not in allowed}
    if digest(old_fixed) != digest(new_fixed):
        raise ValueError("Recovery cannot change model, provider, limits, auth, or runtime")
    if session_identity.get("auto_compaction") is not True:
        raise ValueError("Recovery requires explicit native compaction")
    paths = {
        "checkpoint": destination.with_suffix(".checkpoint.json"),
        "trials": destination.with_suffix(".trials.json"),
        "receipt": destination.with_suffix(".migration.json"),
    }
    if source.resolve() == destination.resolve() or any(p.exists() for p in paths.values()):
        raise FileExistsError("Recovery destination must be isolated and empty")
    original = OptimizerCheckpoint(
        source.with_suffix(".checkpoint.json"), expected_identity, resume=True
    )
    trials = SearchJournal(source.with_suffix(".trials.json"), expected_identity, resume=True)
    state = copy.deepcopy(original._state)
    identity = {**copy.deepcopy(expected_identity), "session": copy.deepcopy(session_identity)}
    state["identity"] = identity
    for op in state["operations"]:
        op["operation_id"] = _operation_id(identity, op["index"], op["segment"], op["request"])
    context = state["session_checkpoint"]
    if context is not None:
        if digest(context["binding"]["identity"]) != digest(old_session):
            raise ValueError("Saved Pi binding differs from the controller's session")
        session_checkpoint(context, context["binding"])
        context["binding"]["identity"] = copy.deepcopy(session_identity)
        session_checkpoint(context, context["binding"])
    OptimizerCheckpoint._validate(state)
    trial_state = {**copy.deepcopy(trials.state), "identity": identity}
    receipt = {
        "schema": "alphahebe.pi-context-recovery.v1",
        "source": str(source.resolve()),
        "old_identity": expected_identity,
        "new_identity": identity,
        "source_checkpoint_sha256": digest(original._state),
        "source_trials_sha256": digest(trials.state),
        "operations_retained": len(state["operations"]),
        "trials_retained": len(trial_state["calls"]),
        "segments_retained": len(state["segments"]),
        "compatibility_proof": copy.deepcopy(compatibility_proof),
        "stochastic_equivalence": False,
    }
    # All validation precedes writes. An interrupted multi-file publication is
    # incomplete, never ready: the receipt is the last publication boundary.
    write_json(paths["checkpoint"], {"state": state, "digest": digest(state)})
    write_json(paths["trials"], {"state": trial_state, "digest": digest(trial_state)})
    OptimizerCheckpoint(paths["checkpoint"], identity, resume=True)
    SearchJournal(paths["trials"], identity, resume=True)
    write_json(paths["receipt"], receipt)
    return receipt

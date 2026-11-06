"""Allowlisted candidate construction, edit audits and revision lineage.

Only the bound artifact adapter can rebuild files into candidates. Search owns
the parent/component choice and budget; mutation cannot assign measured scores.
"""


class WorkflowMutation:
    """Mutation interface for complete-envelope search."""

    def __init__(self, state):
        self.state = state

    def register(self, name):
        state = self.state
        register = getattr(state.runner, "register_candidate", None)
        if not callable(register):
            return
        row = state.rows[name]
        metadata = {
            key: row[key]
            for key in (
                "rationale",
                "diagnosis_id",
                "strategy_id",
                "proposal_kind",
                "repair_attempt",
            )
            if key in row
        }
        try:
            version = register(
                state.candidates[name],
                candidate_id=name,
                parent_ids=tuple(row.get("parents", [row["parent"]])) if row["parent"] else (),
                repair_of=row.get("repair_of"),
                metadata=metadata,
            )
        except BaseException as exc:
            row["status"] = "failed"
            state.fatal = exc
            raise
        if version is not None:
            row["version_id"] = version.version_id

    def read_candidate(self, args):
        state = self.state
        result = {
            "files": state._candidate(args["candidate_id"])["files"],
            "edit_policy": state.owner.edit_policy.identity,
            "editing_instructions": state.owner.edit_policy.instructions,
        }
        describe = getattr(state.owner.adapter, "proposal_instructions", None)
        if callable(describe):
            result["proposal_instructions"] = describe()
        return result

    def edit_audit(self, parent, files, args, diagnosis_id):
        state = self.state
        return state.owner.edit_policy.assess(
            state.rows[parent]["files"],
            files,
            args.get("edit_justifications", {}),
            set(state.diagnoses[diagnosis_id]["evidence_ids"]),
        )

    def revise(self, args, revision):
        state = self.state
        source = args["candidate_id"]
        row = state.rows[source]
        if not isinstance(args["rationale"], str) or not args["rationale"].strip():
            raise ValueError("Revision requires a rationale addressing measured failures")
        candidate = state.owner.adapter.rebuild(state.candidates[source], args["files"])
        text_edits = self.edit_audit(
            source, state.owner.adapter.files(candidate), args, row["diagnosis_id"]
        )
        fingerprint = state.owner.adapter.candidate_digest(candidate)
        for existing_id, existing in state.rows.items():
            if fingerprint == existing["artifact_digest"]:
                raise ValueError(
                    "Revision must be a genuinely new artifact: proposed content matches "
                    f"existing candidate {existing_id!r}. A revision cannot restore an "
                    "existing artifact; its content must differ from every existing "
                    "artifact, not only from its source. Use read_candidate with that "
                    "candidate_id if its files are needed; a full population read is "
                    "not needed to identify this duplicate."
                )
        alignment = state.diagnosis.alignment(
            row["diagnosis_id"],
            row["parent"],
            state.owner.adapter.files(candidate),
            revision_reason=args["rationale"],
        )
        name = self.store_revision(source, candidate, args["rationale"])
        state.rows[name]["edit_audit"] = text_edits
        state.rows[name]["diagnosis_alignment"] = alignment
        state.rows[name].update(revision)
        row["hebe_acceptance"]["status"] = "superseded"
        row["status"] = "superseded"
        self.register(name)
        return {"candidate_id": name, "artifact_digest": fingerprint, "repair_of": source}

    def store_revision(self, source, candidate, rationale):
        state = self.state
        row = state.rows[source]
        name = f"candidate-{len(state.candidates):04d}"
        state.candidates[name] = candidate
        state.rows[name] = {
            "parent": row["parent"],
            "status": "proposed",
            "files": state.owner.adapter.files(candidate),
            "artifact_digest": state.owner.adapter.candidate_digest(candidate),
            "diagnosis_id": row["diagnosis_id"],
            "rationale": rationale,
            "strategy": row["strategy"],
            "strategy_id": row["strategy_id"],
        }
        return name

    def propose(self, args):
        state = self.state
        parent = args["parent_id"]
        if not isinstance(args["rationale"], str) or not args["rationale"].strip():
            raise ValueError("Proposal rationale must be nonempty")
        candidate = state.owner.adapter.rebuild(state.candidates[parent], args["files"])
        text_edits = self.edit_audit(
            parent, state.owner.adapter.files(candidate), args, args["diagnosis_id"]
        )
        alignment = state.diagnosis.alignment(
            args["diagnosis_id"], parent, state.owner.adapter.files(candidate)
        )
        fingerprint = state.owner.adapter.candidate_digest(candidate)
        if fingerprint in {row["artifact_digest"] for row in state.rows.values()}:
            raise ValueError("Candidate duplicates an existing artifact")
        name = f"candidate-{len(state.candidates):04d}"
        state.candidates[name] = candidate
        state.rows[name] = {
            "parent": parent,
            "files": state.owner.adapter.files(candidate),
            "artifact_digest": fingerprint,
            "status": "proposed",
            "diagnosis_id": args["diagnosis_id"],
            "rationale": args["rationale"],
            "diagnosis_alignment": alignment,
            "edit_audit": text_edits,
        }
        state.rows[name]["strategy"] = state.strategy.identity
        state.rows[name]["strategy_id"] = state.strategy_id
        self.register(name)
        return {"candidate_id": name, "artifact_digest": fingerprint}


class BatchMutation(WorkflowMutation):
    """Mutation interface for ordered GEPA/Meta-Harness search."""

    def select_components(self, parent):
        state = self.state
        feature = state.strategy.mutation
        cursor = state.component_cursor[parent]
        components = (
            state.components if feature.component_selection == "all" else [state.components[cursor]]
        )
        if feature.rotate_cursor:
            state.component_cursor[parent] = (cursor + 1) % len(state.components)
        return components

    def merge(self, parent, files):
        """Materialize the component merge already planned by the search owner."""
        state = self.state
        candidate = (
            state.candidates[parent]
            if files == state.rows[parent]["files"]
            else state.owner.adapter.rebuild(state.candidates[parent], files)
        )
        name = self.store(parent, candidate, "Native system-aware component merge", None)
        self.register(name)
        return name

    def store(self, parent, candidate, rationale, diagnosis_id):
        state = self.state
        name = f"candidate-{len(state.candidates):04d}"
        state.candidates[name] = candidate
        state.rows[name] = {
            "parent": parent,
            "parents": list(state.pending["parents"]),
            "status": "proposed",
            "artifact_digest": state.owner.adapter.candidate_digest(candidate),
            "files": state.owner.adapter.files(candidate),
            "rationale": rationale,
            "diagnosis_id": diagnosis_id,
            "strategy": state.strategy.identity,
            "strategy_id": state.strategy_id,
            "proposal_kind": state.pending["kind"],
        }
        state.pending["candidate_id"] = name
        state.component_cursor[name] = max(
            state.component_cursor[p] for p in state.pending["parents"]
        )
        return name

    def propose(self, args):
        state = self.state
        files = args["files"]
        original = state.rows[args["parent_id"]]["files"]
        if not isinstance(files, dict) or set(files) != set(original):
            raise ValueError("Keep the exact component mapping")
        if any(files[k] != original[k] for k in original if k not in state.pending["components"]):
            raise ValueError("Mutation changed an unselected component")
        if not isinstance(args["rationale"], str) or not args["rationale"].strip():
            raise ValueError("Proposal requires a rationale")
        candidate = (
            state.candidates[args["parent_id"]]
            if files == original
            else state.owner.adapter.rebuild(state.candidates[args["parent_id"]], files)
        )
        actual_files = state.owner.adapter.files(candidate)
        alignment = state.diagnosis.alignment(args["diagnosis_id"], args["parent_id"], actual_files)
        text_edits = self.edit_audit(args["parent_id"], actual_files, args, args["diagnosis_id"])
        name = self.store(args["parent_id"], candidate, args["rationale"], args["diagnosis_id"])
        state.rows[name]["diagnosis_alignment"] = alignment
        state.rows[name]["edit_audit"] = text_edits
        self.register(name)
        return {
            "candidate_id": name,
            "artifact_digest": state.rows[name]["artifact_digest"],
        }

    def store_revision(self, source, candidate, rationale):
        state = self.state
        if not state.pending or state.pending.get("candidate_id") != source:
            raise ValueError("Revision must belong to the outstanding comparison")
        files = state.owner.adapter.files(candidate)
        original = state.rows[state.pending["parent"]]["files"]
        if set(files) != set(original) or any(
            files[k] != original[k] for k in original if k not in state.pending["components"]
        ):
            raise ValueError("Revision changed an unselected component")
        return self.store(
            state.pending["parent"], candidate, rationale, state.rows[source]["diagnosis_id"]
        )

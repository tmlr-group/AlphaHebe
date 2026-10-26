"""Register complete candidates before dispatch through the trusted artifact port."""

from __future__ import annotations

from alphahebe.artifacts import ArtifactVersion


class CandidateHistory:
    """An alias index over canonical versions, never a second artifact store."""

    def __init__(self, repository, run_id, adapter, baseline, mutation_policy):
        self.repository, self.run_id, self.adapter = repository, run_id, adapter
        self.baseline, self.policy = baseline, mutation_policy
        self.versions = {"baseline": baseline}
        for version in repository.list_versions(run_id):
            label = version.mutation.get("candidate_id")
            if label:
                self._remember(label, version)
        for attempt in repository.list_attempts(run_id):
            if attempt.method_id == "candidate-history" and attempt.proposal.get("version_id"):
                self._remember(
                    attempt.method_candidate_id,
                    repository.get_version(attempt.proposal["version_id"]),
                )

    def _remember(self, label, version):
        previous = self.versions.get(label)
        if previous is not None and previous != version:
            raise ValueError("Candidate alias refers to different canonical versions")
        self.versions[label] = version

    def register(self, candidate, *, candidate_id, parent_ids, repair_of=None, metadata=None):
        if candidate_id == "baseline":
            if self.adapter.candidate_digest(candidate) != self.baseline.artifact_digest:
                raise ValueError("Baseline registration changed its content")
            return self.baseline
        parents = tuple(self.versions[name] for name in parent_ids)
        if not parents:
            raise ValueError("A proposal must have a registered search parent")
        self.adapter.validate_candidate(
            self.adapter.read_config(self.baseline), candidate, self.policy
        )
        mutation = dict(metadata or {})
        mutation["candidate_id"] = candidate_id
        if repair_of is not None:
            mutation["repair_of"] = self.versions[repair_of].version_id
            mutation["repair_of_candidate_id"] = repair_of
        advanced = getattr(self.adapter, "register_workflow", None)
        if callable(advanced):
            version = advanced(
                parents[0],
                candidate,
                f"proposal-{candidate_id}",
                parent_version_ids=tuple(parent.version_id for parent in parents),
                mutation=mutation,
            )
        else:
            if len(parents) != 1:
                raise ValueError("Artifact adapter must support multi-parent registration")
            version = self.adapter.materialize_workflow(
                parents[0], candidate, f"proposal-{candidate_id}"
            )
            self.repository.record_attempt(
                run_id=self.run_id,
                method_id="candidate-history",
                status="proposed",
                parent_version_ids=(parents[0].version_id,),
                proposal={**mutation, "version_id": version.version_id},
                method_candidate_id=candidate_id,
                idempotency_key=f"history:{candidate_id}:details",
            )
        if (
            not isinstance(version, ArtifactVersion)
            or version.run_id != self.run_id
            or version.parent_version_ids != tuple(parent.version_id for parent in parents)
            or version.artifact_digest != self.adapter.candidate_digest(candidate)
            or self.adapter.read_config(version) != candidate
            or self.repository.get_version(version.version_id) != version
        ):
            raise ValueError("Registered candidate differs from its canonical artifact")
        self.repository.load_payload(version.version_id)
        self._remember(candidate_id, version)
        return version

    def record_state(self, candidate_id, state):
        from alphahebe._internal.json_file import digest

        version = self.versions.get(candidate_id)
        if version is None:
            return
        value = {
            "candidate_id": candidate_id,
            "version_id": version.version_id,
            "state": state.get("status"),
            "admitted": state.get("admission", {}).get("accepted"),
            "acceptance": state.get("hebe_acceptance", {}).get("status"),
        }
        rejected = value["state"] == "rejected"
        self.repository.record_attempt(
            run_id=self.run_id,
            method_id="candidate-state",
            status="rejected" if rejected else "proposed",
            parent_version_ids=version.parent_version_ids,
            proposal=value,
            method_candidate_id=candidate_id,
            rejection_reason="search_rejected" if rejected else None,
            idempotency_key=f"candidate-state:{candidate_id}:{digest(value)}",
        )

    def record_rejection(self, tool, arguments, reason, occurrence):
        from alphahebe._internal.json_file import digest

        parent = (
            arguments.get("parent_id", arguments.get("candidate_id"))
            if isinstance(arguments, dict)
            else None
        )
        version = (
            self.versions.get(parent, self.baseline) if isinstance(parent, str) else self.baseline
        )
        self.repository.record_attempt(
            run_id=self.run_id,
            method_id="candidate-validation",
            status="rejected",
            parent_version_ids=(version.version_id,),
            proposal={"tool": tool, "request_digest": digest(arguments)},
            diagnostics={"error": reason},
            rejection_reason="candidate_validation_failed",
            idempotency_key=f"candidate-rejection:{occurrence}",
        )

    def resolve(self, candidate, candidate_id):
        version = self.versions[candidate_id]
        if (
            version.artifact_digest != self.adapter.candidate_digest(candidate)
            or self.adapter.read_config(version) != candidate
        ):
            raise ValueError("Candidate content changed after registration")
        self.repository.load_payload(version.version_id)
        return version

    def selected(self, candidate, label=None):
        if label is not None and label in self.versions:
            return self.resolve(candidate, label)
        matches = [
            version
            for version in self.versions.values()
            if version.artifact_digest == self.adapter.candidate_digest(candidate)
        ]
        if len({version.version_id for version in matches}) == 1:
            return self.resolve(
                candidate,
                next(name for name, version in self.versions.items() if version == matches[0]),
            )
        return None

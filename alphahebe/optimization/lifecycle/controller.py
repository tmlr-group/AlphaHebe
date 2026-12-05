"""Fixed controller for one versioned prompt mutation."""

from __future__ import annotations

import re
from dataclasses import asdict, replace
from typing import Any

from alphahebe._internal.deadline import Deadline
from alphahebe._internal.json_file import digest
from alphahebe.artifacts import (
    ArtifactVersion,
    PromptArtifactAdapter,
    PromptPatch,
    WorkflowArtifactAdapter,
    WorkflowCandidateProposal,
)
from alphahebe.optimization.evidence import ExecutionEvidence, SearchTrialFeedback
from alphahebe.optimization.evidence.search import SearchNoSubmission
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.control import (
    EvidenceCollector,
    PromptOptimizationResult,
    PromptSearchMethod,
    WorkflowOptimizationResult,
    WorkflowSearchMethod,
)
from alphahebe.optimization.lifecycle.proposal.history import CandidateHistory
from alphahebe.optimization.lifecycle.selection.promotion import gate_decision
from alphahebe.runs import RunPersistenceError, RunRepository

_TRIAL_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class PromptOptimizationController:
    """Propose a text patch, materialize a child, and retain or roll it back."""

    def __init__(
        self,
        method: PromptSearchMethod,
        adapter: PromptArtifactAdapter,
        *,
        promotion_collector: EvidenceCollector,
        repository: RunRepository | None = None,
        run_id: str | None = None,
    ) -> None:
        self._method = method
        self._adapter = adapter
        self._promotion_collector = promotion_collector
        _validate_history_binding(repository, run_id)
        self._repository = repository
        self._run_id = run_id

    def run(self, incumbent_version: ArtifactVersion) -> PromptOptimizationResult:
        previous_selected = (
            self._repository.current_version(self._run_id) if self._repository else None
        )
        incumbent_text = self._adapter.read_prompt(incumbent_version, self._method.target)
        try:
            proposal = self._method.propose(incumbent_text)
        except RunPersistenceError:
            raise
        except Exception as exc:
            self._record_rejected(
                incumbent_version,
                method_id="prompt-search",
                reason="method_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        if proposal.patch.target != self._method.target:
            self._record_rejected(
                incumbent_version,
                method_id=proposal.patch.method_id,
                reason="invalid_proposal",
                error="method returned a patch for a different prompt target",
            )
            raise ValueError("method returned a patch for a different prompt target")
        try:
            candidate_version = _materialize_prompt_candidate(
                self._adapter,
                incumbent_version,
                proposal.patch,
                "candidate",
            )
        except RunPersistenceError:
            raise
        except Exception as exc:
            self._record_rejected(
                incumbent_version,
                method_id=proposal.patch.method_id,
                reason="materialization_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        incumbent = self._collect(incumbent_version, "incumbent")
        candidate = self._collect(candidate_version, "candidate")
        selected, reason = gate_decision(incumbent, candidate)
        selected_version = candidate_version if selected == "candidate" else incumbent_version
        _record_selected_version(
            self._repository,
            self._run_id,
            selected_version,
            previous_selected=previous_selected,
            reason=reason,
            decision_candidate=candidate_version.version_id,
            controller="prompt",
        )
        return PromptOptimizationResult(
            selected=selected,
            selected_version=selected_version,
            reason=reason,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate_version=candidate_version,
            incumbent=incumbent,
            candidate=candidate,
        )

    def _collect(
        self,
        version: ArtifactVersion,
        candidate_id: str,
    ) -> ExecutionEvidence:
        return _collect_promotion_evidence(self._promotion_collector, version, candidate_id)

    def _record_rejected(
        self,
        parent: ArtifactVersion,
        *,
        method_id: str,
        reason: str,
        error: str,
    ) -> None:
        if self._repository is None or self._run_id is None:
            return
        self._repository.record_attempt(
            run_id=self._run_id,
            method_id=method_id,
            status="rejected",
            parent_version_ids=(parent.version_id,),
            diagnostics={"error": error},
            rejection_reason=reason,
            idempotency_key=f"prompt:{reason}:attempt",
        )


class TrialBudgetExceeded(RuntimeError):
    """Raised before a trial that would exceed its execution-count budget."""


class _MeteredSearchTrials:
    """Validate, materialize, and execute search trials through one shared path."""

    def __init__(
        self,
        *,
        incumbent_version: ArtifactVersion,
        incumbent_config: Any,
        adapter: WorkflowArtifactAdapter,
        search_collector: EvidenceCollector,
        budget: TrialBudget,
        mutation_policy: object,
        repository: RunRepository | None = None,
        run_id: str | None = None,
        allow_failed_candidates: bool = False,
        allow_unscored_baseline: bool = False,
    ) -> None:
        self._incumbent_version = incumbent_version
        self._incumbent_config = incumbent_config
        self._adapter = adapter
        self._search_collector = search_collector
        self._budget = budget
        self._mutation_policy = mutation_policy
        self._trials_used = 0
        self._allow_failed_candidates = allow_failed_candidates
        self._allow_unscored_baseline = allow_unscored_baseline
        self._parents: dict[str, ArtifactVersion] = {}
        self._ambiguous_parents: set[str] = set()
        self._history = (
            CandidateHistory(repository, run_id, adapter, incumbent_version, mutation_policy)
            if repository is not None
            else None
        )

    def register_candidate(self, candidate, **kwargs):
        if self._history is None:
            return None
        return self._history.register(candidate, **kwargs)

    def record_candidate_state(self, candidate_id, state):
        if self._history is not None:
            self._history.record_state(candidate_id, state)

    def record_candidate_rejection(self, tool, arguments, reason, occurrence):
        if self._history is not None:
            self._history.record_rejection(tool, arguments, reason, occurrence)

    def registered_version(self, candidate, label=None):
        return self._history.selected(candidate, label) if self._history else None

    @property
    def trials_used(self) -> int:
        return self._trials_used

    def version_for(self, candidate_id: str):
        """Return the canonical version for a measured search label."""
        if candidate_id == "baseline":
            return self._incumbent_version
        return self._parents.get(candidate_id)

    def run(
        self,
        candidate: Any,
        *,
        candidate_id: str,
        parent_id: str | None = None,
        timeout_s: float | None = None,
        batch=None,
        artifact_candidate_id=None,
    ) -> SearchTrialFeedback:
        version, execution_id, deadline = self._prepare_trial(
            candidate,
            candidate_id=candidate_id,
            parent_id=parent_id,
            timeout_s=timeout_s,
            batch=batch,
            artifact_candidate_id=artifact_candidate_id,
        )
        if batch is None and self._allow_failed_candidates:
            # A returned terminal failure can consume a public candidate slot.
            # A thrown dispatch/evidence error has no returned receipt and must
            # still stop recovery, never become a synthetic no-submission.
            evidence = self._search_collector.collect(version, execution_id, **deadline.kwargs())
            if not isinstance(evidence, ExecutionEvidence):
                raise TypeError("Public collector must return ExecutionEvidence")
            if (
                evidence.artifact_digest != version.artifact_digest
                or evidence.candidate_id != execution_id
            ):
                raise ValueError("Public evidence identity mismatch")
        elif batch is None:
            evidence = _collect_evidence(
                self._search_collector, version, execution_id, deadline=deadline
            )
        else:
            evidence = self._search_collector.collect_batch(
                version, execution_id, batch=batch, **deadline.kwargs()
            )
            if not isinstance(evidence, ExecutionEvidence):
                raise TypeError("Batch collector must return ExecutionEvidence")
            if (
                evidence.artifact_digest != version.artifact_digest
                or evidence.candidate_id != execution_id
            ):
                raise ValueError("Batch evidence identity mismatch")
        if (
            self._allow_unscored_baseline
            and candidate_id == "baseline"
            and evidence.status == "failed"
        ):
            if (evidence.error or "").startswith("SearchNoSubmission: "):
                self._remember_parent(candidate_id, version)
                raise SearchNoSubmission(evidence.error.removeprefix("SearchNoSubmission: "))
            if "execution failed (SearchNoSubmission)" not in (evidence.error or ""):
                raise RuntimeError(evidence.error)
            if candidate_id == "baseline":
                self._remember_parent(candidate_id, version)
            raise SearchNoSubmission("No eligible public round")
        feedback = self._trial_feedback(evidence, batch, candidate_id=candidate_id)
        self._remember_parent(candidate_id, version)
        return feedback

    def _prepare_trial(
        self,
        candidate,
        *,
        candidate_id,
        parent_id,
        timeout_s,
        batch,
        reserve=True,
        artifact_candidate_id=None,
    ):
        deadline = Deadline(timeout_s)
        if batch is not None:
            from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch

            if not isinstance(batch, SearchBatch):
                raise TypeError("batch must be SearchBatch")
            if not callable(getattr(self._search_collector, "collect_batch", None)):
                raise ValueError("Search collector must support actual batch execution")
        if not isinstance(candidate_id, str) or not _TRIAL_LABEL.fullmatch(candidate_id):
            raise ValueError("candidate_id must be a safe non-empty trial label")
        if parent_id in self._ambiguous_parents:
            raise ValueError("Search parent label is ambiguous; use unique lineage labels")
        if parent_id is not None and parent_id not in self._parents:
            raise ValueError("Search parent must reference an evaluated candidate")
        self._adapter.validate_candidate(
            self._incumbent_config,
            candidate,
            self._mutation_policy,
        )
        if self._trials_used >= self._budget.max_trials:
            raise TrialBudgetExceeded(
                f"Workflow trial budget exhausted ({self._budget.max_trials})"
            )
        next_trial = self._trials_used + 1
        if reserve:
            self._trials_used = next_trial
        execution_id = f"trial-{next_trial:06d}-{candidate_id}"
        if artifact_candidate_id is not None:
            if self._history is None:
                raise ValueError("Registered artifact requires a canonical history binding")
            version = self._history.resolve(candidate, artifact_candidate_id)
        else:
            version = _materialize_validated_workflow(
                self._adapter,
                self._parents[parent_id] if parent_id is not None else self._incumbent_version,
                candidate,
                execution_id,
            )
        return version, execution_id, deadline

    def _remember_parent(self, candidate_id, version):
        if candidate_id in self._parents:
            self._ambiguous_parents.add(candidate_id)
        else:
            self._parents[candidate_id] = version

    def _trial_feedback(self, evidence, batch, *, candidate_id):
        if (
            self._allow_failed_candidates
            and candidate_id != "baseline"
            and evidence.status == "failed"
        ):
            error = str(evidence.error or "")
            if error.startswith("SearchNoSubmission: "):
                raise SearchNoSubmission(error.removeprefix("SearchNoSubmission: "))
            match = re.search(r"execution failed \(([^)]+)\)", error)
            failure_type = match.group(1) if match else "candidate_execution_failed"
            if failure_type == "SearchNoSubmission":
                # Preserve the public no-submission projection used before
                # terminal infrastructure failures became recoverable slots.
                raise SearchNoSubmission("No eligible public round")
            raise SearchNoSubmission(
                f"Diana candidate execution failed ({failure_type}); "
                f"execution={evidence.candidate_id}; no official score"
            )
        feedback = SearchTrialFeedback.from_execution(evidence)
        if batch is not None:
            if len(evidence.rewards) != len(batch.example_ids):
                raise ValueError("Batch evidence must contain one reward per occurrence")
            feedback = replace(
                feedback,
                diagnostics={
                    "batch": asdict(batch),
                    "scores": list(evidence.rewards),
                    "evidence_ids": list(evidence.trajectory_refs),
                },
            )
        return feedback

    def restore_trial(
        self,
        candidate,
        *,
        feedback,
        candidate_id,
        parent_id=None,
        timeout_s=None,
        batch=None,
        artifact_candidate_id=None,
    ):
        """Restore a committed measurement's count and lineage without execution."""
        version, execution_id, _ = self._prepare_trial(
            candidate,
            candidate_id=candidate_id,
            parent_id=parent_id,
            timeout_s=timeout_s,
            batch=batch,
            reserve=False,
            artifact_candidate_id=artifact_candidate_id,
        )
        if (
            not isinstance(feedback, SearchTrialFeedback)
            or feedback.candidate_id != execution_id
            or feedback.artifact_digest != version.artifact_digest
        ):
            raise ValueError("Trial receipt does not match restored execution identity")
        reconcile = getattr(self._search_collector, "reconcile", None)
        if reconcile is not None:
            evidence = reconcile(version, execution_id, batch=batch, consume=False)
            equivalent = (
                None
                if evidence is None
                else digest(
                    asdict(self._trial_feedback(evidence, batch, candidate_id=candidate_id))
                )
            )
            if equivalent is None or equivalent != digest(asdict(feedback)):
                raise ValueError("Trial receipt differs from its persisted execution evidence")
            reconcile(version, execution_id, batch=batch)
        self._trials_used += 1
        self._remember_parent(candidate_id, version)
        return feedback

    def reconcile_trial(
        self,
        candidate,
        *,
        candidate_id,
        parent_id=None,
        timeout_s=None,
        batch=None,
        artifact_candidate_id=None,
    ):
        """Query the collector's receipt; never repeat an uncertain dispatch."""
        reconcile = getattr(self._search_collector, "reconcile", None)
        if reconcile is None:
            return None
        version, execution_id, _ = self._prepare_trial(
            candidate,
            candidate_id=candidate_id,
            parent_id=parent_id,
            timeout_s=timeout_s,
            batch=batch,
            reserve=False,
            artifact_candidate_id=artifact_candidate_id,
        )
        evidence = reconcile(version, execution_id, batch=batch, consume=False)
        return (
            self._trial_feedback(evidence, batch, candidate_id=candidate_id)
            if evidence is not None
            else None
        )


class WorkflowOptimizationController:
    """Run one optimizer behind fixed validation, execution, and promotion authority."""

    def __init__(
        self,
        method: WorkflowSearchMethod,
        adapter: WorkflowArtifactAdapter,
        *,
        budget: TrialBudget,
        mutation_policy: object,
        search_collector: EvidenceCollector,
        promotion_collector: EvidenceCollector | None = None,
        public_only: bool = False,
        allow_unscored_baseline: bool = False,
        repository: RunRepository | None = None,
        run_id: str | None = None,
    ) -> None:
        method_id = method.method_id
        if not isinstance(method_id, str) or not method_id.strip():
            raise ValueError("method.method_id must be a non-empty string")
        self._method = method
        self._method_id = method_id
        self._adapter = adapter
        self._search_collector = search_collector
        self._promotion_collector = promotion_collector
        self._public_only = public_only
        self._allow_unscored_baseline = allow_unscored_baseline
        if public_only and promotion_collector is not None:
            raise ValueError("public-only controller must not receive a promotion collector")
        if not public_only and promotion_collector is None:
            raise ValueError("promotion collector is required for protected optimization")
        self._budget = budget
        self._mutation_policy = mutation_policy
        _validate_history_binding(repository, run_id)
        self._repository = repository
        self._run_id = run_id

    def run(self, incumbent_version: ArtifactVersion) -> WorkflowOptimizationResult:
        previous_selected = (
            self._repository.current_version(self._run_id) if self._repository else None
        )
        incumbent_config = self._adapter.read_config(incumbent_version)
        if self._adapter.candidate_digest(incumbent_config) != incumbent_version.artifact_digest:
            raise ValueError("incumbent candidate does not match its module version")

        trials = _MeteredSearchTrials(
            incumbent_version=incumbent_version,
            incumbent_config=incumbent_config,
            adapter=self._adapter,
            search_collector=self._search_collector,
            budget=self._budget,
            mutation_policy=self._mutation_policy,
            repository=self._repository,
            run_id=self._run_id,
            allow_failed_candidates=self._public_only,
            allow_unscored_baseline=self._allow_unscored_baseline,
        )
        try:
            proposal = self._method.optimize(
                incumbent_config,
                budget=self._budget,
                run_trial=trials,
            )
        except TrialBudgetExceeded as exc:
            return self._rejected(
                incumbent_version,
                reason="trial_budget_exhausted",
                error=str(exc),
                trial_count=trials.trials_used,
            )
        except RunPersistenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - optimizer boundary fails closed
            if self._allow_unscored_baseline:
                raise
            return self._rejected(
                incumbent_version,
                reason="method_failed",
                error=f"{type(exc).__name__}: {exc}",
                trial_count=trials.trials_used,
            )

        invalid = self._proposal_error(incumbent_version, incumbent_config, proposal)
        if invalid is not None:
            return self._rejected(
                incumbent_version,
                reason="invalid_proposal",
                error=invalid,
                proposal=(proposal if isinstance(proposal, WorkflowCandidateProposal) else None),
                trial_count=trials.trials_used,
            )
        try:
            candidate_digest = self._adapter.candidate_digest(proposal.candidate_config)
        except RunPersistenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - provider identity boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="invalid_proposal",
                error=f"{type(exc).__name__}: {exc}",
                proposal=proposal,
                trial_count=trials.trials_used,
            )
        if candidate_digest == incumbent_version.artifact_digest:
            if self._public_only:
                _record_selected_version(
                    self._repository,
                    self._run_id,
                    incumbent_version,
                    previous_selected=previous_selected,
                    reason="no_change_public",
                    decision_candidate=incumbent_version.version_id,
                    controller="public",
                )
                return WorkflowOptimizationResult(
                    selected="public_best",
                    selected_version=incumbent_version,
                    reason="no_change_public",
                    method_id=self._method_id,
                    proposal=proposal,
                    incumbent_version=incumbent_version,
                    trial_count=trials.trials_used,
                )
            return self._rejected(
                incumbent_version,
                reason="no_change",
                error="candidate Workflow digest is unchanged",
                proposal=proposal,
                artifact_digest=candidate_digest,
                trial_count=trials.trials_used,
            )

        try:
            candidate_version = trials.registered_version(
                proposal.candidate_config, proposal.search_record.get("selected")
            )
            if candidate_version is None:
                candidate_version = _materialize_validated_workflow(
                    self._adapter,
                    incumbent_version,
                    proposal.candidate_config,
                    "candidate",
                )
        except RunPersistenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - materialization boundary fails closed
            return self._rejected(
                incumbent_version,
                reason="materialization_failed",
                error=f"{type(exc).__name__}: {exc}",
                proposal=proposal,
                artifact_digest=candidate_digest,
                trial_count=trials.trials_used,
            )
        if self._public_only:
            best_label = proposal.search_record.get("best")
            selected_version = trials.registered_version(proposal.candidate_config, best_label)
            if selected_version is None:
                selected_version = trials.version_for(best_label)
            if selected_version is None:
                raise ValueError("public best candidate has no canonical measured version")
            _record_selected_version(
                self._repository,
                self._run_id,
                selected_version,
                previous_selected=previous_selected,
                reason="best_public",
                decision_candidate=selected_version.version_id,
                controller="public",
            )
            return WorkflowOptimizationResult(
                selected="public_best",
                selected_version=selected_version,
                reason="best_public",
                method_id=self._method_id,
                proposal=proposal,
                incumbent_version=incumbent_version,
                candidate_version=candidate_version,
                trial_count=trials.trials_used,
            )

        incumbent = _collect_promotion_evidence(
            self._promotion_collector, incumbent_version, "incumbent"
        )
        candidate = _collect_promotion_evidence(
            self._promotion_collector, candidate_version, "candidate"
        )
        selected, reason = gate_decision(incumbent, candidate)
        selected_version = candidate_version if selected == "candidate" else incumbent_version
        _record_selected_version(
            self._repository,
            self._run_id,
            selected_version,
            previous_selected=previous_selected,
            reason=reason,
            decision_candidate=candidate_version.version_id,
            controller="workflow",
        )
        return WorkflowOptimizationResult(
            selected=selected,
            selected_version=(candidate_version if selected == "candidate" else incumbent_version),
            reason=reason,
            method_id=self._method_id,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate_version=candidate_version,
            incumbent=incumbent,
            candidate=candidate,
            trial_count=trials.trials_used,
        )

    def _proposal_error(
        self,
        incumbent_version: ArtifactVersion,
        incumbent_config: Any,
        proposal: object,
    ) -> str | None:
        if not isinstance(proposal, WorkflowCandidateProposal):
            return "method did not return a WorkflowCandidateProposal"
        if proposal.method_id != self._method_id:
            return "proposal method_id does not match the selected method"
        if proposal.parent_artifact_digest != incumbent_version.artifact_digest:
            return "proposal is stale for the incumbent Workflow"
        try:
            self._adapter.validate_candidate(
                incumbent_config,
                proposal.candidate_config,
                self._mutation_policy,
            )
        except RunPersistenceError:
            raise
        except Exception as exc:  # noqa: BLE001 - validation boundary is recorded
            return f"{type(exc).__name__}: {exc}"
        return None

    def _rejected(
        self,
        incumbent_version: ArtifactVersion,
        *,
        reason: str,
        error: str,
        proposal: WorkflowCandidateProposal | None = None,
        artifact_digest: str | None = None,
        trial_count: int,
    ) -> WorkflowOptimizationResult:
        if self._repository is not None and self._run_id is not None:
            self._repository.record_attempt(
                run_id=self._run_id,
                method_id=self._method_id,
                status="rejected",
                parent_version_ids=(incumbent_version.version_id,),
                proposal={"artifact_digest": artifact_digest},
                diagnostics={"error": error, "trial_count": trial_count},
                rejection_reason=reason,
                idempotency_key=f"workflow:{reason}:{trial_count}:attempt",
            )
        return WorkflowOptimizationResult(
            selected="incumbent",
            selected_version=incumbent_version,
            reason=reason,
            method_id=self._method_id,
            proposal=proposal,
            incumbent_version=incumbent_version,
            candidate=ExecutionEvidence(
                candidate_id="candidate",
                status="failed",
                artifact_digest=artifact_digest,
                error=error,
            ),
            trial_count=trial_count,
        )


def _validate_history_binding(
    repository: RunRepository | None,
    run_id: str | None,
) -> None:
    if (repository is None) != (run_id is None):
        raise ValueError("repository and run_id must be configured together")
    if repository is not None and not isinstance(repository, RunRepository):
        raise TypeError("repository must be a RunRepository")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        raise ValueError("run_id must be non-empty")


def _record_selected_version(
    repository, run_id, version, *, previous_selected, reason, decision_candidate, controller
):
    """Replay the original choice without overriding a later explicit artifact switch."""
    if repository is None:
        return
    metadata = {
        "kind": "controller-decision",
        "controller": controller,
        "decision_candidate_version_id": decision_candidate,
    }
    for selection in repository.list_selections(run_id):
        if selection["metadata"] != metadata:
            continue
        if (
            selection["status"] != "complete"
            or selection["selected_version_id"] != version.version_id
            or selection["reason"] != reason
        ):
            raise ValueError("Controller decision changed during replay")
        return
    repository.record_selection(
        run_id=run_id,
        selected_version_id=version.version_id,
        expected_previous_version_id=previous_selected,
        reason=reason,
        idempotency_key=f"{controller}-selection:{decision_candidate}",
        metadata=metadata,
    )


def _collect_evidence(
    collector: EvidenceCollector,
    version: ArtifactVersion,
    candidate_id: str,
    *,
    deadline: Deadline | None = None,
) -> ExecutionEvidence:
    try:
        evidence = collector.collect(
            version, candidate_id, **(deadline.kwargs() if deadline is not None else {})
        )
    except RunPersistenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - experiment boundary must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            artifact_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )
    if evidence.candidate_id != candidate_id:
        raise ValueError(f"adapter returned {evidence.candidate_id!r} for {candidate_id!r}")
    if evidence.artifact_digest != version.artifact_digest:
        raise ValueError("execution evidence does not match the requested artifact version")
    return evidence


def _materialize_validated_workflow(
    adapter: WorkflowArtifactAdapter,
    parent: ArtifactVersion,
    candidate: Any,
    candidate_id: str,
) -> ArtifactVersion:
    """Materialize one child and prove it still names the validated candidate."""

    expected_digest = adapter.candidate_digest(candidate)
    version = adapter.materialize_workflow(parent, candidate, candidate_id)
    if not isinstance(version, ArtifactVersion):
        raise TypeError("materialize_workflow must return a ArtifactVersion")
    if version.parent_version_id != parent.version_id:
        raise ValueError("materialized Workflow version has the wrong parent")
    if version.artifact_digest != expected_digest:
        raise ValueError("materialized Workflow version has the wrong digest")
    resolved = adapter.read_config(version)
    if resolved != candidate:
        raise ValueError("materialized artifact does not match the validated candidate")
    if adapter.candidate_digest(resolved) != expected_digest:
        raise ValueError("materialized artifact has the wrong digest")
    return version


def _materialize_prompt_candidate(
    adapter: PromptArtifactAdapter,
    parent: ArtifactVersion,
    patch: PromptPatch,
    candidate_id: str,
) -> ArtifactVersion:
    """Materialize one prompt child and verify its lineage and text projection."""

    version = adapter.materialize(parent, patch, candidate_id)
    if not isinstance(version, ArtifactVersion):
        raise TypeError("materialize must return an ArtifactVersion")
    if version.parent_version_id != parent.version_id:
        raise ValueError("materialized prompt version has the wrong parent")
    if adapter.read_prompt(version, patch.target) != patch.after_text:
        raise ValueError("materialized prompt artifact does not contain the proposed text")
    return version


def _collect_promotion_evidence(
    collector: EvidenceCollector,
    version: ArtifactVersion,
    candidate_id: str,
) -> ExecutionEvidence:
    """Convert malformed adapter evidence into failed promotion evidence."""

    try:
        return _collect_evidence(collector, version, candidate_id)
    except RunPersistenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - Workflow promotion must fail closed
        return ExecutionEvidence(
            candidate_id=candidate_id,
            status="failed",
            artifact_digest=version.artifact_digest,
            error=f"{type(exc).__name__}: {exc}",
        )

"""Compose declared Diana envelopes without imposing classification semantics.

Existing repository-bound artifact adapters retain mutation and CAS authority;
Diana owns execution. Search projections are available only on training leaves.
The final evaluator and its receipts remain separate from search.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

from alphahebe._internal.json_file import digest, write_json
from alphahebe.artifacts import ArtifactVersion
from alphahebe.integrations.diana.runtime.execution import (
    DianaEvidenceCollector,
    EvaluationEnvelope,
)
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.controller import _MeteredSearchTrials
from alphahebe.optimization.lifecycle.evaluation.batching import TaskBatchCollector
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector
from alphahebe.optimization.lifecycle.evaluation.resuming import JournalEvidenceCollector
from alphahebe.optimization.lifecycle.selection.promotion import gate_decision
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
from alphahebe.runs.operations import export_artifact
from alphahebe.runs.search_journal import SearchJournal
from alphahebe.workflows.fixed.task import (
    WorkflowTask,
    call_factory,
    check_target_identity,
    factory_identity,
    require_keys,
)


def _baseline(adapter, source, *, output, resume):
    path = Path(output) / "private" / "diana-baseline.json"
    if resume and path.exists():
        version = adapter.repository.get_version(json.loads(path.read_text())["version_id"])
    else:
        if resume:
            phase = Path(output) / "private" / "phase.json"
            if not phase.exists() or json.loads(phase.read_text()) != {"stage": "initializing"}:
                raise FileNotFoundError("Diana baseline marker is missing after initialization")
        version = adapter.seed(source)
        write_json(path, {"version_id": version.version_id})
    return version


def _verify_selected_export(repository, version, destination):
    """Reject a missing, foreign or corrupt selected export without rewriting it."""
    manifest = json.loads((destination / "manifest.json").read_text())
    if manifest["version"] != json.loads(json.dumps(asdict(version))):
        raise ValueError("Diana selected export has a different artifact version")
    if (destination / "payload.bin").read_bytes() != repository.load_payload(
        version.version_id
    ).content:
        raise ValueError("Diana selected export differs from its canonical CAS payload")


def source_candidate(
    *, repository, run_id, output, resume, workspace, revision, mutable_files, base_dir=None
):
    """Bind the existing source adapter to a clean pinned tree and exact allowlist."""
    from alphahebe.integrations.bindings.source import SourceMutationPolicy, SourceSelector
    from alphahebe.integrations.bindings.source_search import SourceFileAdapter
    from alphahebe.integrations.diana.harnesses.source import SourceArtifactAdapter

    if (
        not isinstance(mutable_files, list)
        or not mutable_files
        or len(set(mutable_files)) != len(mutable_files)
    ):
        raise ValueError("mutable_files must be a nonempty list of unique paths")
    workspace = Path(workspace)
    if not workspace.is_absolute():
        workspace = Path(base_dir or Path.cwd()) / workspace
    policy = SourceMutationPolicy(
        frozenset(SourceSelector(path, "replace_file") for path in mutable_files)
    )
    adapter = SourceArtifactAdapter(repository, run_id, revision=revision, policy=policy)
    baseline = _baseline(adapter, workspace, output=output, resume=resume)
    return {
        "candidate_kind": "source",
        "baseline": baseline,
        "version_adapter": adapter,
        "artifact_adapter": SourceFileAdapter(adapter.materializer),
        "mutation_policy": policy,
    }


def configuration_candidate(*, repository, run_id, output, resume, agent, mutable_paths):
    """Use the existing bounded configuration adapter as an agent.json view."""
    from alphahebe.artifacts.structured import ConfigSelector, StructuredMutationPolicy
    from alphahebe.integrations.bindings.configuration_search import ConfigurationFileAdapter
    from alphahebe.integrations.diana.runtime.artifacts import ConfigurationArtifactAdapter

    if not isinstance(mutable_paths, list) or not mutable_paths:
        raise ValueError("mutable_paths must be a nonempty list of configuration paths")
    selectors = frozenset(ConfigSelector(tuple(path)) for path in mutable_paths)
    if len(selectors) != len(mutable_paths):
        raise ValueError("mutable_paths must be unique")
    policy = StructuredMutationPolicy(selectors)
    adapter = ConfigurationArtifactAdapter(repository, run_id, policy=policy)
    baseline = _baseline(adapter, agent, output=output, resume=resume)
    return {
        "candidate_kind": "configuration",
        "baseline": baseline,
        "version_adapter": adapter,
        "artifact_adapter": ConfigurationFileAdapter(adapter, adapter.validate_artifact),
        "mutation_policy": policy,
    }


def training_projection(*, collector, executor):
    """Adapt the existing authorized Diana training records to a leaf projection."""
    from alphahebe.integrations.diana.optimization.search_feedback import TrainingFeedback
    from alphahebe.optimization.evidence import SearchTrialFeedback

    project = TrainingFeedback(collector, executor)

    def public(evidence):
        return {"execution": project(SearchTrialFeedback.from_execution(evidence))}

    return public


def evox_training_projection(*, collector, executor, metric_keys=None):
    """Reuse the bounded EvoX/Circle projection, including authorized error verdicts."""
    from alphahebe.integrations.diana.benchmarks.evox import EvoXTrainingFeedback
    from alphahebe.optimization.evidence import SearchTrialFeedback

    options = {} if metric_keys is None else {"metric_keys": tuple(metric_keys)}
    project = EvoXTrainingFeedback(collector, executor, **options)

    def public(evidence):
        return {"execution": project(SearchTrialFeedback.from_execution(evidence))}

    return public


def _envelope(spec, repeats):
    require_keys(
        spec,
        {
            "envelope",
            "executor",
            "projection",
            "public_input",
            "training_guidance",
            "model_identity",
        },
        "Diana leaf",
    )
    settings = copy.deepcopy(spec["envelope"])
    if not isinstance(settings, dict) or "configuration" not in settings:
        raise ValueError("Diana leaf requires an explicit EvaluationEnvelope configuration")
    configuration = settings["configuration"]
    if not isinstance(configuration, dict):
        raise ValueError("Diana envelope configuration must be a mapping")
    if "num_samples" in configuration and configuration["num_samples"] != repeats:
        raise ValueError(
            "Diana num_samples must agree with execution.repeats; declare one sampling recipe"
        )
    configuration["num_samples"] = repeats
    return EvaluationEnvelope(**settings)


def _validate_envelope(requested, executor):
    effective = getattr(executor, "envelope", None)
    if not isinstance(effective, EvaluationEnvelope):
        raise ValueError("Diana executor must expose its effective EvaluationEnvelope")
    before, after = asdict(requested), asdict(effective)
    expected_imports, actual_imports = before.pop("imports"), after.pop("imports")
    if digest(before) != digest(after) or not set(expected_imports) <= set(actual_imports):
        raise ValueError("Diana executor does not honor the configured evaluation envelope")


def _leaf(spec, envelope, *, context, authority, slot):
    local = {
        **context,
        "envelope": envelope,
        "output_root": context["execution_dir"] / authority / slot,
    }
    executor = call_factory(spec["executor"], local)
    _validate_envelope(envelope, executor)
    effective_model = (
        call_factory(spec["model_identity"], {**local, "executor": executor})
        if "model_identity" in spec
        else getattr(executor, "model_identity", None)
    )
    check_target_identity(context["config"].models.get("target"), effective_model)
    identity = {
        "envelope": envelope.public_identity(),
        "executor": executor.identity,
        "binding": factory_identity(spec["executor"], base_dir=context["base_dir"]),
        "target_model": effective_model,
    }
    if "model_identity" in spec:
        identity["model_identity_binding"] = factory_identity(
            spec["model_identity"], base_dir=context["base_dir"]
        )
    if authority == "search":
        identity["public_input"] = copy.deepcopy(spec.get("public_input", {}))
        identity["training_guidance"] = copy.deepcopy(spec.get("training_guidance", {}))
        if "projection" in spec:
            identity["projection"] = factory_identity(
                spec["projection"], base_dir=context["base_dir"]
            )
    digest(identity)
    repository, run_id = context["repository"], context["run_id"]
    recorder = RepositoryEvidenceCollector(
        DianaEvidenceCollector(repository, executor),
        repository,
        run_id=run_id,
        authority=authority,
        envelope=identity,
    )
    journal_path = context["output"] / "private" / f"diana-{authority}-{slot}.json"
    collector = JournalEvidenceCollector(
        recorder,
        SearchJournal(
            journal_path,
            identity,
            resume=context["resume"]
            and (not context.get("initializing", False) or journal_path.exists()),
        ),
        repository,
        run_id,
        authority,
        access_token=context["access_token"] if authority == "promotion" else None,
    )
    return collector, executor, identity


def _projection(spec, collector, executor, context):
    project = None
    if "projection" in spec:
        project = call_factory(
            spec["projection"], {**context, "collector": collector, "executor": executor}
        )
        if not callable(project):
            raise TypeError("Diana training projection factory must return a callable")

    def public(evidence):
        row = project(evidence) if project is not None else {}
        if not isinstance(row, dict):
            raise TypeError("Diana training projection must return a mapping")
        # The executor's resolved dataset/runtime digest joins the declared or
        # projected public input, so an audit cannot compare changed datasets.
        value = {
            **copy.deepcopy(row),
            "public_input": {
                "resolved_evaluator_digest": evidence.evaluator_digest,
                "input": copy.deepcopy(row.get("public_input", spec.get("public_input", {}))),
            },
        }
        value.setdefault("training_guidance", copy.deepcopy(spec.get("training_guidance", {})))
        value.setdefault(
            "executions",
            [{"status": evidence.status, "trajectory_refs": list(evidence.trajectory_refs)}],
        )
        return value

    return public


def create_diana_task(config, context):
    """Bind YAML envelopes to existing adapters, durable leaves and ordered batches."""
    task, candidate = config.task["options"], config.candidate["options"]
    require_keys(task, {"splits", "promotion", "final_audit"}, "Diana task")
    require_keys(candidate, {"setup"}, "Diana candidate")
    require_keys(config.execution["options"], set(), "Diana execution")
    require_keys(config.acceptance["options"], set(), "Diana acceptance")
    if config.execution["workers"] != 1:
        raise ValueError("Diana ordered composition requires execution.workers=1")
    if set(task["splits"]) != {"train", "selection"} or any(
        not rows for rows in task["splits"].values()
    ):
        raise ValueError("Diana task requires nonempty train and selection splits")
    promotion_enabled = config.acceptance["promotion"] == "independent"
    if promotion_enabled != ("promotion" in task):
        raise ValueError("Diana independent acceptance requires its own promotion envelope")
    if "final_audit" in task and not promotion_enabled:
        raise ValueError("Diana final_audit requires independent promotion")
    for name in ("promotion", "final_audit"):
        if name in task and set(task[name]) & {"projection", "public_input", "training_guidance"}:
            raise ValueError(f"Protected {name} cannot configure a training projection")
    envelopes = {}
    for split, rows in task["splits"].items():
        for name, spec in rows.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Diana task IDs must be nonempty strings")
            if split == "selection" and set(spec) & {
                "projection",
                "public_input",
                "training_guidance",
            }:
                raise ValueError("Selection cannot configure a training projection")
            envelopes[(split, name)] = _envelope(spec, config.execution["repeats"])
    protected = (
        _envelope(task["promotion"], config.execution["repeats"]) if promotion_enabled else None
    )
    final_envelope = (
        _envelope(task["final_audit"], config.execution["repeats"])
        if "final_audit" in task
        else None
    )
    supplied = call_factory(candidate["setup"], context)
    if not isinstance(supplied, dict):
        raise TypeError("Diana setup factory must return a mapping")
    require_keys(
        supplied,
        {
            "candidate_kind",
            "baseline",
            "version_adapter",
            "artifact_adapter",
            "mutation_policy",
            "read_only_context",
            "component_map",
            "edit_policy",
        },
        "Diana setup result",
    )
    if supplied.get("candidate_kind") != config.candidate["kind"]:
        raise ValueError("Diana setup does not support the configured candidate.kind")
    baseline, version_adapter, adapter = (
        supplied["baseline"],
        supplied["version_adapter"],
        supplied["artifact_adapter"],
    )
    if (
        not isinstance(baseline, ArtifactVersion)
        or context["repository"].get_version(baseline.version_id) != baseline
    ):
        raise ValueError("Diana baseline must be a version from the configured repository")
    if baseline.run_id != context["run_id"]:
        raise ValueError("Diana baseline belongs to a different run")
    incumbent = version_adapter.read_config(baseline)
    if adapter.candidate_digest(incumbent) != baseline.artifact_digest:
        raise ValueError("Diana candidate view differs from its versioned artifact")
    context = {
        **context,
        **supplied,
        "incumbent": incumbent,
        "materializer": getattr(version_adapter, "materializer", None),
    }
    identity = {
        "schema": "alphahebe.diana-task.v1",
        "baseline": baseline.artifact_digest,
        "setup": factory_identity(candidate["setup"], base_dir=config.base_dir),
        "splits": {},
    }
    splits = {}
    for split, rows in task["splits"].items():
        splits[split], identity["splits"][split] = {}, {}
        for name, spec in rows.items():
            slot = digest([split, name])[:24]
            collector, executor, leaf_identity = _leaf(
                spec, envelopes[(split, name)], context=context, authority="search", slot=slot
            )
            if split == "train":
                projection = _projection(spec, collector, executor, context)
            else:

                def projection(evidence):
                    return {}

            splits[split][name] = (collector, projection)
            identity["splits"][split][name] = leaf_identity
    batches = TaskBatchCollector(splits, identity=identity)
    trials = _MeteredSearchTrials(
        incumbent_version=baseline,
        incumbent_config=incumbent,
        adapter=version_adapter,
        search_collector=batches,
        budget=TrialBudget(config.search["max_trials"]),
        mutation_policy=supplied["mutation_policy"],
    )
    promote = None
    resolve_selected = None
    if promotion_enabled:
        collector, _executor, promotion_identity = _leaf(
            task["promotion"], protected, context=context, authority="promotion", slot="protected"
        )
        identity["promotion"] = promotion_identity
        audit_collector = None
        if final_envelope is not None:
            audit_collector, _, audit_identity = _leaf(
                task["final_audit"],
                final_envelope,
                context=context,
                authority="promotion",
                slot="final-audit",
            )
            identity["final_audit"] = audit_identity
        scoring = dict(config.search["scoring"])
        for key in ("quality_bounds", "extra_quality_bounds"):
            if scoring.get(key) is not None:
                scoring[key] = tuple(scoring[key])
        scoring = ScoringConfig(**scoring)

        def promote(proposal):
            if proposal.parent_artifact_digest != baseline.artifact_digest:
                raise ValueError("Diana promotion proposal has a stale parent")
            version_adapter.validate_candidate(
                incumbent, proposal.candidate_config, supplied["mutation_policy"]
            )
            candidate_version = version_adapter.materialize_workflow(
                baseline, proposal.candidate_config, "promotion-candidate"
            )
            before = collector.collect(baseline, "incumbent")
            if before.status != "complete":
                raise RuntimeError("Independent Diana incumbent evaluation did not complete")
            after = collector.collect(candidate_version, "candidate")
            # Reuse every canonical gate guard; only map the explicitly declared
            # task direction on copies, retaining raw protected measurements.
            selected, reason = gate_decision(
                replace(before, score=scoring.utility(before.score))
                if before.score is not None
                else before,
                replace(after, score=scoring.utility(after.score))
                if after.score is not None
                else after,
            )
            if reason == "higher_promotion_score" and scoring.quality_direction == "minimize":
                reason = "lower_promotion_score"
            if reason == "evaluator_mismatch":
                raise RuntimeError(
                    "Independent Diana evaluations have different evaluator identities"
                )
            selected_version = candidate_version if selected == "candidate" else baseline
            rejected = after.status != "complete"
            outcome = (
                "rejected" if rejected else "promoted" if selected == "candidate" else "retained"
            )
            context["repository"].record_promotion(
                run_id=context["run_id"],
                incumbent_execution_id=collector.execution_id_for("incumbent"),
                candidate_execution_id=collector.execution_id_for("candidate"),
                selected_version_id=selected_version.version_id,
                outcome=outcome,
                reason=reason,
                idempotency_key="diana-final-promotion",
            )
            collector.journal.finish()
            destination = context["output"] / "selected"
            if not destination.exists():
                export_artifact(context["repository"], selected_version.version_id, destination)
            _verify_selected_export(context["repository"], selected_version, destination)
            decision = {
                "status": "rejected" if rejected else "measured",
                "completion_status": "completed_with_rejected_candidate"
                if rejected
                else "completed",
                "promoted": selected == "candidate",
                "selected": selected,
                "reason": reason,
                "selected_version": selected_version.version_id,
                "before": before.score,
                "after": after.score,
                "candidate_status": after.status,
                "candidate_error": after.error,
            }
            if audit_collector is not None:
                audit = audit_collector.collect(selected_version, "final-audit")
                if audit.status != "complete":
                    raise RuntimeError("Selected Diana artifact final audit did not complete")
                audit_collector.journal.finish()
                decision["final_audit"] = {
                    "status": "complete",
                    "score": audit.score,
                    "execution_id": audit_collector.execution_id_for("final-audit"),
                }
            return decision

        def resolve_selected(proposal, decision):
            version = context["repository"].get_version(decision["selected_version"])
            if version.run_id != context["run_id"]:
                raise ValueError("Diana selected version belongs to another run")
            if context["repository"].current_version(context["run_id"]) != version.version_id:
                raise ValueError(
                    "Diana selected version differs from its durable promotion decision"
                )
            _verify_selected_export(context["repository"], version, context["output"] / "selected")
            return version_adapter.read_config(version)

    return WorkflowTask(
        incumbent,
        adapter,
        trials,
        tuple(splits["train"]),
        feedback=batches.feedback,
        feedback_identity=batches.identity,
        read_only_context=supplied.get("read_only_context", {}),
        component_map=supplied.get("component_map"),
        edit_policy=supplied.get("edit_policy"),
        promotion=promote,
        identity=identity,
        selection_ids=tuple(splits["selection"]),
        candidate_kind=supplied["candidate_kind"],
        resolve_selected=resolve_selected,
    )

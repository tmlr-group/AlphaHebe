"""Explicit packaged strategy declarations; guidance never grants authority."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StrategySkill:
    id: str
    phase: str
    slot: str | None
    artifact_kinds: tuple[str, ...]
    owner: str
    evidence: tuple[str, ...]
    sources: tuple[str, ...]


_HARNESS = ("prompt", "source", "configuration")
_GEPA = "gepa@0632cdb5dcc052e690eab439e1b4a7e3e9cfe407"
_HEBE = "AlphaHebe@d8206ea:optimizer"
_SKILLOPT = "microsoft/SkillOpt@e4ea6a6771e797ef820cdd8bfea64c57e0481065"


def _skill(id, phase, owner, *, slot=None, kinds=_HARNESS, evidence=(), sources=(_HEBE,)):
    return StrategySkill(id, phase, slot, kinds, owner, evidence, sources)


_DECLARATIONS = (
    _skill("lifecycle", "common", "optimizer.workflow.AgentWorkflowOptimizer"),
    _skill(
        "diagnosis/trajectory-reflection",
        "diagnosis",
        "optimizer.diagnosis.BatchDiagnosis",
        evidence=("training_trace",),
        sources=(_GEPA, _HEBE),
    ),
    _skill(
        "diagnosis/success-failure-contrast",
        "diagnosis",
        "optimizer.diagnosis.BatchDiagnosis",
        evidence=("training_trace",),
        sources=(_SKILLOPT, _HEBE),
    ),
    _skill(
        "diagnosis/dependency-feedback",
        "diagnosis",
        "text_opt_methods.textgrad.steps.TextGradSteps",
        kinds=("prompt",),
        evidence=("forward_graph",),
        sources=("textgrad==0.1.8",),
    ),
    _skill(
        "mutation/full-rewrite",
        "mutation",
        "optimizer.mutation.WorkflowMutation",
        kinds=("prompt",),
        evidence=("diagnosis",),
    ),
    _skill(
        "mutation/source-replacement",
        "mutation",
        "optimizer.mutation.WorkflowMutation",
        kinds=("source",),
        evidence=("diagnosis", "authorized_source"),
    ),
    _skill(
        "mutation/workflow-edit",
        "mutation",
        "optimizer.mutation.WorkflowMutation",
        kinds=("configuration",),
        evidence=("diagnosis",),
    ),
    _skill(
        "search/parent-selection/example-coverage",
        "search",
        "optimizer.batched.BatchToolState",
        slot="parent_selection",
        sources=(_GEPA, _HEBE),
    ),
    _skill(
        "search/parent-selection/archive-guided",
        "search",
        "optimizer.batched.BatchToolState",
        slot="parent_selection",
        evidence=("measured_frontier",),
    ),
    _skill(
        "search/task-selection/epoch-shuffle",
        "search",
        "optimizer.batched.BatchToolState",
        slot="task_selection",
        sources=(_GEPA, _HEBE),
    ),
    _skill(
        "search/task-selection/seeded-shuffle",
        "search",
        "optimizer.batched.BatchToolState",
        slot="task_selection",
    ),
    _skill(
        "search/admission/strict-improvement",
        "search",
        "optimizer.batched.BatchToolState",
        slot="admission",
        evidence=("paired_measurements",),
        sources=(_GEPA, _HEBE),
    ),
    _skill(
        "search/admission/measured-exploration",
        "search",
        "optimizer.batched.BatchToolState",
        slot="admission",
        evidence=("paired_measurements",),
    ),
    _skill(
        "search/continuation/feedback-only",
        "search",
        "search.revisions.RevisionSearchConfig",
        slot="continuation",
    ),
    _skill(
        "search/continuation/repair-until-pass",
        "search",
        "search.revisions.RevisionSearchConfig",
        slot="continuation",
        evidence=("frozen_checks",),
    ),
    _skill(
        "search/continuation/sequential-repair",
        "search",
        "search.revisions.RevisionSearchConfig",
        slot="continuation",
        evidence=("frozen_checks",),
    ),
    _skill(
        "acceptance/paired-quality",
        "acceptance",
        "optimizer.acceptance.WorkflowAcceptance",
        evidence=("paired_measurements",),
    ),
    _skill(
        "acceptance/repair-preservation",
        "acceptance",
        "optimizer.acceptance.WorkflowAcceptance",
        evidence=("paired_measurements", "frozen_checks"),
    ),
)
CATALOG = {skill.id: skill for skill in _DECLARATIONS}
if len(CATALOG) != len(_DECLARATIONS):
    raise RuntimeError("Duplicate packaged strategy skill IDs")


def strategy_skill(id):
    if not isinstance(id, str) or id not in CATALOG:
        raise ValueError(f"Unknown packaged strategy skill {id!r}")
    return CATALOG[id]

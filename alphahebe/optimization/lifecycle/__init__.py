"""Public contracts and controllers for the candidate lifecycle."""

from alphahebe.artifacts import (
    ArtifactVersion,
    PromptArtifactAdapter,
    PromptCandidateProposal,
    PromptPatch,
    RolePromptTarget,
    WorkflowArtifactAdapter,
    WorkflowCandidateProposal,
    text_digest,
)
from alphahebe.optimization.evidence import ExecutionCost, ExecutionEvidence, SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts import SearchTrialRunner, TrialBudget
from alphahebe.optimization.lifecycle.contracts.control import (
    PROMPT_CONTROL_INTERFACE_VERSION,
    WORKFLOW_CONTROL_INTERFACE_VERSION,
    EvidenceCollector,
    PromptOptimizationResult,
    PromptSearchMethod,
    WorkflowOptimizationResult,
    WorkflowSearchMethod,
)
from alphahebe.optimization.lifecycle.controller import (
    PromptOptimizationController,
    TrialBudgetExceeded,
    WorkflowOptimizationController,
)
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector

__all__ = [
    "PromptCandidateProposal",
    "EvidenceCollector",
    "ExecutionCost",
    "ExecutionEvidence",
    "PromptOptimizationResult",
    "RepositoryEvidenceCollector",
    "PROMPT_CONTROL_INTERFACE_VERSION",
    "PromptArtifactAdapter",
    "PromptPatch",
    "PromptSearchMethod",
    "ArtifactVersion",
    "RolePromptTarget",
    "SearchTrialFeedback",
    "PromptOptimizationController",
    "WorkflowCandidateProposal",
    "TrialBudget",
    "WORKFLOW_CONTROL_INTERFACE_VERSION",
    "WorkflowOptimizationController",
    "WorkflowOptimizationResult",
    "WorkflowArtifactAdapter",
    "WorkflowSearchMethod",
    "TrialBudgetExceeded",
    "SearchTrialRunner",
    "text_digest",
]

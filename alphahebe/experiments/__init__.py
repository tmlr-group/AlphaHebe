"""Configuration-driven baseline experiments over the pinned AlphaDiana runtime."""

from alphahebe.experiments.config import BaselineSpec, SpecificationError, load_spec, merge_cli
from alphahebe.experiments.runner import run_baseline
from alphahebe.experiments.unified import (
    BudgetLedger,
    BudgetSpec,
    CapabilityBlocked,
    UnifiedPlan,
    UnifiedSpecificationError,
    capability_matrix,
    compile_config,
    option_ledger,
)

__all__ = [
    "BaselineSpec",
    "BudgetLedger",
    "BudgetSpec",
    "CapabilityBlocked",
    "SpecificationError",
    "UnifiedPlan",
    "UnifiedSpecificationError",
    "capability_matrix",
    "compile_config",
    "load_spec",
    "merge_cli",
    "option_ledger",
    "run_baseline",
]

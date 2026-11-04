"""Shared method contracts, registry, and cross-artifact frontends."""

from alphahebe.text_opt_methods.capabilities import OptimizerCapabilities
from alphahebe.text_opt_methods.registry import (
    OptimizerRegistry,
    OptimizerSpec,
    builtin_optimizer_specs,
)
from alphahebe.workflows.optimize_anything import (
    OptimizeAnythingRequest,
    OptimizeAnythingResult,
    TextCandidate,
    optimize_anything,
)

__all__ = [
    "OptimizeAnythingRequest",
    "OptimizeAnythingResult",
    "OptimizerCapabilities",
    "OptimizerRegistry",
    "OptimizerSpec",
    "TextCandidate",
    "builtin_optimizer_specs",
    "optimize_anything",
]

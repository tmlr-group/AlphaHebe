"""Legacy Python import surface; implementation uses strategy capabilities.

New callers use BatchSearchConfig/BatchToolState and WorkflowFeatures. Existing
constructor inputs are expanded once by optimizer.legacy, never runtime modes.
"""

from alphahebe.optimization.optimizer._policy_backend import native_helpers
from alphahebe.optimization.optimizer.batched import BatchToolState as GEPAToolState
from alphahebe.optimization.optimizer.legacy import GEPASearchConfig

__all__ = ["GEPASearchConfig", "GEPAToolState", "native_helpers"]

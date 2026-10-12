"""Pinned optional implementations of coverage, epoch sampling and lineage merge.

Algorithm provenance is retained independently of the caller's feature choices.
"""

from types import SimpleNamespace

from alphahebe.methods.gepa.provenance import PIN as PIN
from alphahebe.methods.gepa.provenance import backend_identity as backend_identity


def native_helpers():
    try:
        from gepa.gepa_utils import (
            find_dominator_programs,
            select_program_candidate_from_pareto_front,
        )
        from gepa.proposer.merge import (
            MergeProposer,
            sample_and_attempt_merge_programs_by_common_predictors,
        )
        from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
    except ImportError as exc:
        raise ImportError(
            "Coverage/epoch/merge features require the pinned alphahebe[gepa] extra"
        ) from exc
    return SimpleNamespace(
        frontier=find_dominator_programs,
        select=select_program_candidate_from_pareto_front,
        merge=sample_and_attempt_merge_programs_by_common_predictors,
        merge_type=MergeProposer,
        sampler=EpochShuffledBatchSampler,
    )

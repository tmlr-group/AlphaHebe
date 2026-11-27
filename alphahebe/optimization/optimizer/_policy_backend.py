"""Pinned optional implementations of coverage, epoch sampling and lineage merge.

Algorithm provenance is retained independently of the caller's feature choices.
"""

import math
from types import SimpleNamespace

from alphahebe.optimization.methods.text.gepa.provenance import PIN as PIN
from alphahebe.optimization.methods.text.gepa.provenance import backend_identity as backend_identity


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

    def merge(scores, rng, candidates, performed, programs, parents, **kwargs):
        # Native merging iterates sets of component keys. Dense integer keys
        # preserve seeded choices across processes with different hash seeds.
        components = sorted(programs[0])
        indexed = [
            {index: program[name] for index, name in enumerate(components)} for program in programs
        ]
        # The native helper also uses aggregate scores as ancestor weights.
        # Preserve positive-score behavior; signed/zero utilities instead use
        # positive ranks with the same ordering and ties. Measured scores and
        # admission comparisons remain outside this sampling adapter.
        weights = scores
        if min(scores) <= 0 or not math.isfinite(sum(scores)):
            ranks = {score: index + 1 for index, score in enumerate(sorted(set(scores)))}
            weights = [ranks[score] for score in scores]
        result = sample_and_attempt_merge_programs_by_common_predictors(
            weights, rng, candidates, performed, indexed, parents, **kwargs
        )
        if result is None:
            return None
        files, first, second, ancestor = result
        return (
            {name: files[index] for index, name in enumerate(components)},
            first,
            second,
            ancestor,
        )

    def merge_batch(rng, scores1, scores2):
        # The pinned subsampler forms a set of task IDs too. Translate only
        # identities; keep its bucket allocation and random draw algorithm.
        tasks = sorted(set(scores1) & set(scores2))
        selected = MergeProposer.select_eval_subsample_for_merged_program(
            SimpleNamespace(rng=rng),
            {index: scores1[task] for index, task in enumerate(tasks)},
            {index: scores2[task] for index, task in enumerate(tasks)},
        )
        return [tasks[index] for index in selected]

    return SimpleNamespace(
        frontier=find_dominator_programs,
        select=select_program_candidate_from_pareto_front,
        merge=merge,
        merge_batch=merge_batch,
        sampler=EpochShuffledBatchSampler,
    )

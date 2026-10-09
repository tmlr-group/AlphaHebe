"""Configurable same-iteration candidate search, independent of mutation methods.

The optimizer supplies measured acceptance/audit outcomes and stores history.
This module decides whether to continue a revision chain; it never scores tasks,
chooses GEPA versus Meta-Harness, or changes the original comparison anchor.
"""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RevisionSearchConfig:
    """Select a revision strategy and its budget (excluding the initial draft).

    ``sequential-repair`` runs every revision and ranks all measured artifacts.
    ``repair-until-pass`` is the original strict, early-stopping strategy.
    Both keep the original diagnosis and comparison parent. ``feedback-only`` records failed
    checks but leaves admission to the method, without mandatory revisions.
    """

    strategy: str = "feedback-only"
    max_revisions: int = 0
    score_weights: tuple[float, float, float] = (1.0, 1.0, 1.0)
    quality_bounds: tuple[float, float] = (0.0, 1.0)
    extra_score_mode: str = "net-improvement"

    def __post_init__(self):
        if not isinstance(self.strategy, str) or self.strategy not in {
            "sequential-repair",
            "repair-until-pass",
            "feedback-only",
        }:
            raise ValueError("Unknown revision search strategy")
        if type(self.max_revisions) is not int or self.max_revisions < 0:
            raise ValueError("max_revisions must be a nonnegative integer")
        if self.strategy == "feedback-only" and self.max_revisions:
            raise ValueError("feedback-only does not use max_revisions")
        for values, length in [(self.score_weights, 3), (self.quality_bounds, 2)]:
            if (
                not isinstance(values, tuple)
                or len(values) != length
                or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
                    for x in values
                )
            ):
                raise ValueError("Search weights and quality bounds must be finite numeric tuples")
        if (
            any(x < 0 for x in self.score_weights)
            or sum(self.score_weights) <= 0
            or not math.isfinite(sum(self.score_weights))
        ):
            raise ValueError("Search weights must be nonnegative with positive sum")
        if self.quality_bounds[0] >= self.quality_bounds[1] or not math.isfinite(
            self.quality_bounds[1] - self.quality_bounds[0]
        ):
            raise ValueError("quality_bounds must have increasing endpoints")
        if not isinstance(self.extra_score_mode, str) or self.extra_score_mode not in {
            "net-improvement",
            "accuracy",
        }:
            raise ValueError("Unknown extra_score_mode")
        if self.strategy != "sequential-repair" and (
            self.score_weights != (1.0, 1.0, 1.0)
            or self.quality_bounds != (0.0, 1.0)
            or self.extra_score_mode != "net-improvement"
        ):
            raise ValueError("Composite scoring settings require sequential-repair")

    @property
    def identity(self):
        return {"schema": "alphahebe.revision-search.v3", **asdict(self)}

    @property
    def guidance(self):
        if self.strategy != "sequential-repair":
            return ""
        return (
            f" Search policy: sequential-repair, {self.max_revisions} revisions after the draft. "
            "Always complete every revision even when declared checks pass. repair_required "
            "means continue this search, not necessarily a remaining error. Inherit the latest "
            "measured version and keep the original comparison tasks and declarations. "
            "The configured composite score overrides method minibatch admission for this "
            "chain: normalized quality, repair fraction, and "
            + (
                "extra-task accuracy. "
                if self.extra_score_mode == "accuracy"
                else "net extra-task improvement. "
            )
            + "The controller selects the best measured version only after the entire chain."
        )

    def decide(self, *, unresolved, attempt):
        if type(unresolved) is not bool or type(attempt) is not int or attempt < 0:
            raise ValueError("Revision decision requires a boolean outcome and integer attempt")
        if self.strategy == "sequential-repair":
            return {
                "status": "repair_required" if attempt < self.max_revisions else "released",
                "attempt": attempt,
                "max_attempts": self.max_revisions,
                "unresolved": unresolved,
                "next_action": "Continue the measured revision chain even if checks passed."
                if attempt < self.max_revisions
                else "Rank every measured version by the configured composite score.",
            }
        if self.strategy == "feedback-only":
            status = "released"
            action = (
                "Feedback-only mode; unresolved checks do not grant repair success."
                if unresolved
                else "Apply the method score rule; no unresolved declared checks."
            )
        elif not unresolved:
            status = "released"
            action = "Apply the method score rule; no unresolved declared checks."
        elif attempt < self.max_revisions:
            status = "repair_required"
            action = "Read failure evidence and call revise_candidate before continuing."
        else:
            status = "rejected"
            action = "Reject this candidate; preserve unresolved evidence for the next iteration."
        return {
            "status": status,
            "attempt": attempt,
            "max_attempts": self.max_revisions,
            "unresolved": unresolved,
            "next_action": action,
        }

    def next_revision(self, source, row):
        """Bind inheritance to a measured, outstanding failure, never the seed."""
        gate = row.get("hebe_acceptance", {})
        attempt = row.get("repair_attempt", 0)
        if (
            self.strategy not in {"sequential-repair", "repair-until-pass"}
            or gate.get("status") != "repair_required"
            or type(attempt) is not int
            or not 0 <= attempt < self.max_revisions
        ):
            raise ValueError("Candidate has no outstanding Hebe revision requirement")
        return {"repair_of": source, "repair_attempt": attempt + 1}

    def score(self, quality, acceptance, audit, *, reference=False):
        """Compose measured quality, declared repairs and net extra-task changes."""
        lo, hi = self.quality_bounds
        if (
            isinstance(quality, bool)
            or not isinstance(quality, (int, float))
            or not math.isfinite(quality)
            or not lo <= quality <= hi
        ):
            raise ValueError("Measured quality is outside configured quality_bounds")
        checks = [c for c in (acceptance or {}).get("checks", []) if c["kind"] == "repair"]
        if not checks:
            raise ValueError("Composite search requires declared repair checks")
        if (
            audit.get("status") != "measured"
            or not audit.get("example_ids")
            or audit.get("counts", {}).get("unverified", 0)
        ):
            raise ValueError("Composite search requires complete extra-task measurements")
        count = len(audit["example_ids"])
        if not reference and any(not c.get("agreement_verified") for c in audit["cases"]):
            raise ValueError("Extra-task scoring requires explicit binary agreement outcomes")

        gains = 0 if reference else sum(c["incorrect_to_correct"] for c in audit["cases"])
        losses = 0 if reference else sum(c["correct_to_incorrect"] for c in audit["cases"])
        if not reference and len(audit["cases"]) != count:
            raise ValueError("Extra-task counts do not match measured occurrences")
        fixed = sum(c["status"] == "passed" for c in checks)
        net = (gains - losses) / count
        before_accuracy = after_accuracy = None
        extra_term = net
        if self.extra_score_mode == "accuracy":
            cases = audit["cases"]
            if len(cases) != count or any(
                not c.get("agreement_verified")
                or c.get("before_agreement") not in (0, 1)
                or c.get("after_agreement") not in (0, 1)
                for c in cases
            ):
                raise ValueError(
                    "Extra accuracy requires measured binary agreement for both versions"
                )
            before_accuracy = sum(c["before_agreement"] for c in cases) / count
            after_accuracy = sum(c["after_agreement"] for c in cases) / count
            extra_term = before_accuracy if reference else after_accuracy
        terms = ((quality - lo) / (hi - lo), fixed / len(checks), extra_term)
        total = sum(w * t for w, t in zip(self.score_weights, terms, strict=True)) / sum(
            self.score_weights
        )
        return {
            "score": total,
            "quality": quality,
            "quality_normalized": terms[0],
            "repairs_fixed": fixed,
            "repair_count": len(checks),
            "repair_fraction": terms[1],
            "extra_gained": gains,
            "extra_lost": losses,
            "extra_count": count,
            "extra_net_fraction": net,
            "extra_score_mode": self.extra_score_mode,
            "extra_component": extra_term,
            "extra_before_accuracy": before_accuracy,
            "extra_after_accuracy": after_accuracy,
            "extra_accuracy": extra_term if self.extra_score_mode == "accuracy" else None,
            "weights": list(self.score_weights),
        }

    def select(self, rows, last, parent, parent_score):
        """Keep all measured versions eligible; ties retain the earlier version."""
        chain = []
        current = last
        while current != parent:
            if current in chain or current not in rows or "search_score" not in rows[current]:
                raise ValueError("Incomplete or cyclic measured revision chain")
            chain.append(current)
            current = rows[current].get("repair_of", parent)
        chain.reverse()
        if len(chain) != self.max_revisions + 1:
            raise ValueError("Run every configured revision before selecting")
        winner, best = parent, parent_score["score"]
        for name in chain:
            score = rows[name]["search_score"]["score"]
            if score > best:
                winner, best = name, score
        return {
            "strategy": self.strategy,
            "candidates": chain,
            "selected": winner,
            "before": parent_score["score"],
            "after": best,
            "accepted": winner != parent,
            "criterion": "revision-composite",
            "parent_score": parent_score,
        }


def resolve_revision_search(search_config, max_repair_attempts):
    """Keep the existing entrypoint while rejecting two configuration authorities."""
    if search_config is not None:
        if max_repair_attempts is not None:
            raise ValueError("Use search_config or max_repair_attempts, not both")
        if not isinstance(search_config, RevisionSearchConfig):
            raise ValueError("search_config must be RevisionSearchConfig")
        return search_config
    attempts = 0 if max_repair_attempts is None else max_repair_attempts
    if type(attempts) is not int or attempts < 0:
        raise ValueError("max_repair_attempts must be a nonnegative integer")
    return RevisionSearchConfig("repair-until-pass" if attempts else "feedback-only", attempts)

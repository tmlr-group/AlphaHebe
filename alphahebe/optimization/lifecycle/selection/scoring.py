"""Declared task-score semantics for measured candidate ranking.

Raw evaluator observations stay unchanged. This configuration maps an explicitly
chosen objective to a higher-is-better search utility and opts into additional
measured components; absent evidence never becomes a measured zero.
"""

import math
from dataclasses import asdict, dataclass


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _bounds(value, name):
    if value is None:
        return
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError(f"{name} must be a pair of increasing finite endpoints")
    lo, hi = (_number(endpoint, name) for endpoint in value)
    if lo >= hi or not math.isfinite(hi - lo):
        raise ValueError(f"{name} must be a pair of increasing finite endpoints")


@dataclass(frozen=True)
class ScoringConfig:
    """Rank quality alone by default; checks and extra tasks are explicit capabilities.

    Numeric extra scores follow the same objective direction. Bounds normalize
    unlike components before their weighted mean. An unbounded quality-only
    objective is allowed, including arbitrary continuous minimization objectives.
    """

    quality_direction: str = "maximize"
    quality_bounds: tuple[float, float] | None = None
    quality_weight: float = 1.0
    repair_weight: float = 0.0
    extra_weight: float = 0.0
    extra_mode: str = "none"
    extra_quality_bounds: tuple[float, float] | None = None

    def __post_init__(self):
        if not isinstance(self.quality_direction, str) or self.quality_direction not in {
            "maximize",
            "minimize",
        }:
            raise ValueError("quality_direction must be maximize or minimize")
        _bounds(self.quality_bounds, "quality_bounds")
        _bounds(self.extra_quality_bounds, "extra_quality_bounds")
        weights = (self.quality_weight, self.repair_weight, self.extra_weight)
        for weight in weights:
            if _number(weight, "Score weight") < 0:
                raise ValueError("Score weights must be nonnegative")
        if sum(weights) <= 0 or not math.isfinite(sum(weights)):
            raise ValueError("Score weights must have a positive finite sum")
        if not isinstance(self.extra_mode, str) or self.extra_mode not in {
            "none",
            "accuracy",
            "net-improvement",
            "quality",
            "quality-improvement",
        }:
            raise ValueError("Unknown extra_mode")
        if self.extra_mode == "none" and self.extra_weight:
            raise ValueError("extra_weight requires an enabled extra_mode")
        if self.extra_quality_bounds is not None and self.extra_mode not in {
            "quality",
            "quality-improvement",
        }:
            raise ValueError("extra_quality_bounds requires numeric extra scoring")
        if self.quality_weight and (self.repair_weight or self.extra_weight):
            if self.quality_bounds is None:
                raise ValueError("Composite scoring requires explicit quality_bounds")
        if (
            self.extra_mode in {"quality", "quality-improvement"}
            and (self.quality_weight or self.repair_weight)
            and self.extra_quality_bounds is None
        ):
            raise ValueError("Composite numeric extra scoring requires extra_quality_bounds")

    @property
    def identity(self):
        return {"schema": "alphahebe.scoring.v1", **asdict(self)}

    @property
    def requires_extra(self):
        return self.extra_mode != "none"

    @property
    def guidance(self):
        components = [f"measured quality ({self.quality_direction})"]
        if self.repair_weight:
            components.append("declared measured repair fraction")
        if self.requires_extra:
            components.append(
                {
                    "accuracy": "extra-task accuracy",
                    "net-improvement": "net extra-task improvement",
                    "quality": "extra-task numerical quality",
                    "quality-improvement": "extra-task numerical quality improvement",
                }[self.extra_mode]
            )
        return " Configured scoring components: " + ", ".join(components) + "."

    def utility(self, quality, *, extra=False):
        """Return search utility without changing the retained raw measurement."""
        value = _number(quality, "Measured quality")
        bounds = self.extra_quality_bounds if extra else self.quality_bounds
        if bounds is None:
            return value if self.quality_direction == "maximize" else -value
        lo, hi = bounds
        if not lo <= value <= hi:
            raise ValueError("Measured quality is outside configured quality_bounds")
        normalized = (value - lo) / (hi - lo)
        return normalized if self.quality_direction == "maximize" else 1 - normalized

    def score(self, quality, acceptance=None, audit=None, *, reference=False):
        return self._compose(quality, acceptance, audit, reference=reference)

    def _compose(self, quality, acceptance, audit, *, reference=False, legacy_repairs=False):
        quality_term = self.utility(quality)
        checks = None
        fixed = repair_term = None
        if self.repair_weight or legacy_repairs:
            checks = [c for c in (acceptance or {}).get("checks", []) if c["kind"] == "repair"]
            if not checks:
                raise ValueError("Composite search requires declared repair checks")
            if not legacy_repairs and any(
                c.get("status") not in {"passed", "failed"} for c in checks
            ):
                raise ValueError("Repair scoring requires complete measured repair checks")
            fixed = sum(c["status"] == "passed" for c in checks)
            repair_term = fixed / len(checks)

        gains = losses = count = net = None
        before_accuracy = after_accuracy = extra_term = None
        before_quality = after_quality = None
        if self.requires_extra:
            if (
                not audit
                or audit.get("status") != "measured"
                or not audit.get("example_ids")
                or audit.get("counts", {}).get("unverified", 0)
            ):
                raise ValueError("Composite search requires complete extra-task measurements")
            count = len(audit["example_ids"])
            cases = audit.get("cases", [])
            if len(cases) != count:
                raise ValueError("Extra-task counts do not match measured occurrences")
            if self.extra_mode in {"accuracy", "net-improvement"}:
                if any(not c.get("agreement_verified") for c in cases):
                    raise ValueError(
                        "Extra-task scoring requires explicit binary agreement outcomes"
                    )
                gains = 0 if reference else sum(c["incorrect_to_correct"] for c in cases)
                losses = 0 if reference else sum(c["correct_to_incorrect"] for c in cases)
                net = (gains - losses) / count
                extra_term = net
                if self.extra_mode == "accuracy":
                    if any(
                        c.get("before_agreement") not in (0, 1)
                        or c.get("after_agreement") not in (0, 1)
                        for c in cases
                    ):
                        raise ValueError(
                            "Extra accuracy requires measured binary agreement for both versions"
                        )
                    before_accuracy = sum(c["before_agreement"] for c in cases) / count
                    after_accuracy = sum(c["after_agreement"] for c in cases) / count
                    extra_term = before_accuracy if reference else after_accuracy
            else:
                if any(c.get("status") not in {"better", "worse", "unchanged"} for c in cases):
                    raise ValueError("Numeric extra scoring requires comparable measured outputs")
                old = [self.utility(c["before_score"], extra=True) for c in cases]
                new = [self.utility(c["after_score"], extra=True) for c in cases]
                before_quality = sum(c["before_score"] for c in cases) / count
                after_quality = sum(c["after_score"] for c in cases) / count
                if self.extra_mode == "quality":
                    extra_term = sum(old if reference else new) / count
                else:
                    extra_term = (
                        0
                        if reference
                        else sum(b - a for a, b in zip(old, new, strict=True)) / count
                    )

        weights = (self.quality_weight, self.repair_weight, self.extra_weight)
        terms = (quality_term, repair_term, extra_term)
        total = sum(w * term for w, term in zip(weights, terms, strict=True) if w) / sum(weights)
        return {
            "score": total,
            "quality": quality,
            "quality_normalized": quality_term,
            "quality_direction": self.quality_direction,
            "repairs_fixed": fixed,
            "repair_count": len(checks) if checks is not None else None,
            "repair_fraction": repair_term,
            "extra_gained": gains,
            "extra_lost": losses,
            "extra_count": count,
            "extra_net_fraction": net,
            "extra_score_mode": self.extra_mode,
            "extra_component": extra_term,
            "extra_before_accuracy": before_accuracy,
            "extra_after_accuracy": after_accuracy,
            "extra_accuracy": extra_term if self.extra_mode == "accuracy" else None,
            "extra_before_quality": before_quality,
            "extra_after_quality": after_quality,
            "weights": list(weights),
        }


def resolve_scoring(search_config, scoring_config):
    """Reject competing task-score authorities before an optimizer can execute."""
    if scoring_config is None:
        if search_config.strategy == "sequential-repair":
            return search_config.scoring
        return ScoringConfig()
    if not isinstance(scoring_config, ScoringConfig):
        raise ValueError("scoring_config must be ScoringConfig")
    if (
        search_config.score_weights != (1.0, 1.0, 1.0)
        or search_config.quality_bounds != (0.0, 1.0)
        or search_config.extra_score_mode != "net-improvement"
    ):
        raise ValueError("Use scoring_config or legacy revision scoring settings, not both")
    if search_config.strategy != "sequential-repair" and (
        scoring_config.repair_weight or scoring_config.requires_extra
    ):
        raise ValueError("Composite scoring requires sequential-repair")
    return scoring_config

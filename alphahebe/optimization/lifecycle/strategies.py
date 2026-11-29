"""Immutable, module-owned strategy features and composition validation.

Legacy names are expanded by the entry boundary; runtime owners consume only
these capability records. Choices never grant additional mutation/evidence access.
"""

import math
from dataclasses import asdict, dataclass, field, fields, replace


def _choice(value, values, label):
    if not isinstance(value, str) or value not in values:
        raise ValueError(f"{label} must be one of {', '.join(sorted(values))}")


def _boolean(value, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be a boolean")


@dataclass(frozen=True)
class EvidencePagingPolicy:
    """Character budget and hysteresis for one evidence-page tool result."""

    char_budget: int = 20000
    shrink_fraction: float = 0.2
    shrink_after: int = 2
    grow_after: int = 5

    def __post_init__(self):
        for name in ("char_budget", "shrink_after", "grow_after"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"evidence.{name} must be a positive integer")
        if (
            isinstance(self.shrink_fraction, bool)
            or not isinstance(self.shrink_fraction, (int, float))
            or not math.isfinite(self.shrink_fraction)
            or not 0 < self.shrink_fraction < 1
        ):
            raise ValueError("evidence.shrink_fraction must be finite and between zero and one")

    def observe(self, state, char_count):
        """Advance hysteresis after one rendered page and return the next state."""
        if not isinstance(state, EvidencePagingState):
            raise TypeError("Evidence paging state required")
        if type(char_count) is not int or char_count < 0:
            raise ValueError("Rendered evidence size must be a nonnegative integer")
        next_state = replace(state, last_char_count=char_count)
        if char_count > self.char_budget:
            over = state.consecutive_over + 1
            next_state = replace(
                next_state,
                consecutive_over=over,
                consecutive_under=0,
                last_action="hold",
            )
            if over >= self.shrink_after and state.page_size > 1:
                step = max(1, math.ceil(state.page_size * self.shrink_fraction))
                return (
                    replace(
                        next_state,
                        page_size=max(1, state.page_size - step),
                        consecutive_over=0,
                        last_action="shrink",
                    ),
                    "shrink",
                )
            return next_state, None
        if char_count < self.char_budget * 0.8:
            under = state.consecutive_under + 1
            next_state = replace(
                next_state,
                consecutive_under=under,
                consecutive_over=0,
                last_action="hold",
            )
            if under >= self.grow_after and state.page_size < state.max_page_size:
                step = max(1, math.ceil(state.page_size * self.shrink_fraction))
                return (
                    replace(
                        next_state,
                        page_size=min(state.max_page_size, state.page_size + step),
                        consecutive_under=0,
                        last_action="grow",
                    ),
                    "grow",
                )
            return next_state, None
        return replace(
            next_state,
            consecutive_over=0,
            consecutive_under=0,
            last_action="hold",
        ), None


@dataclass(frozen=True)
class EvidencePagingState:
    """Durable state for character-budget hysteresis."""

    page_size: int
    max_page_size: int
    consecutive_over: int = 0
    consecutive_under: int = 0
    last_char_count: int = 0
    last_action: str = "initial"

    def __post_init__(self):
        if (
            type(self.page_size) is not int
            or type(self.max_page_size) is not int
            or not 1 <= self.page_size <= self.max_page_size
        ):
            raise ValueError("Evidence page sizes must be positive and ordered")
        for name in ("consecutive_over", "consecutive_under", "last_char_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"Evidence paging {name} must be a nonnegative integer")
        if self.last_action not in {"initial", "hold", "shrink", "grow"}:
            raise ValueError("Unknown evidence paging action")


@dataclass(frozen=True)
class DiagnosisFeatures:
    component_targets: bool = True
    evidence_page_size: int | None = None
    evidence_page_char_budget: int = 20000
    evidence_page_shrink_fraction: float = 0.2
    evidence_page_shrink_after: int = 2
    evidence_page_grow_after: int = 5

    def __post_init__(self):
        _boolean(self.component_targets, "diagnosis.component_targets")
        if self.evidence_page_size is not None and (
            type(self.evidence_page_size) is not int or self.evidence_page_size < 1
        ):
            raise ValueError("diagnosis.evidence_page_size must be a positive integer or None")
        EvidencePagingPolicy(
            self.evidence_page_char_budget,
            self.evidence_page_shrink_fraction,
            self.evidence_page_shrink_after,
            self.evidence_page_grow_after,
        )

    @property
    def paging_policy(self):
        return EvidencePagingPolicy(
            self.evidence_page_char_budget,
            self.evidence_page_shrink_fraction,
            self.evidence_page_shrink_after,
            self.evidence_page_grow_after,
        )


@dataclass(frozen=True)
class MutationFeatures:
    component_selection: str = "all"
    rotate_cursor: bool = False
    instructions: str = ""

    def __post_init__(self):
        _choice(self.component_selection, {"all", "round_robin"}, "mutation.component_selection")
        _boolean(self.rotate_cursor, "mutation.rotate_cursor")
        if self.component_selection == "round_robin" and not self.rotate_cursor:
            raise ValueError("round_robin component selection requires rotate_cursor=True")
        if not isinstance(self.instructions, str):
            raise ValueError("mutation.instructions must be text")


@dataclass(frozen=True)
class AcceptanceFeatures:
    output_checks: bool = True
    extra_size: int = 0

    def __post_init__(self):
        _boolean(self.output_checks, "acceptance.output_checks")
        if type(self.extra_size) is not int or self.extra_size < 0:
            raise ValueError("acceptance.extra_size must be a nonnegative integer")


@dataclass(frozen=True)
class SearchFeatures:
    parent_selection: str = "agent"
    batch_sampling: str = "seeded-shuffle"
    frontier_reduction: bool = False
    admission: str = "exploration"
    merge: bool = False

    def __post_init__(self):
        _choice(self.parent_selection, {"agent", "coverage"}, "search.parent_selection")
        _choice(
            self.batch_sampling,
            {"complete", "epoch-shuffled", "seeded-shuffle"},
            "search.batch_sampling",
        )
        _choice(self.admission, {"strict-improvement", "exploration"}, "search.admission")
        _boolean(self.frontier_reduction, "search.frontier_reduction")
        _boolean(self.merge, "search.merge")
        if self.merge and self.parent_selection != "coverage":
            raise ValueError("Lineage merge requires coverage parent selection")
        if self.merge and self.admission != "strict-improvement":
            raise ValueError("Lineage merge requires strict-improvement admission")


@dataclass(frozen=True)
class StrategyChoice:
    id: str
    search: SearchFeatures
    mutation: MutationFeatures

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("Strategy choice id must be nonempty")
        if not isinstance(self.search, SearchFeatures) or not isinstance(
            self.mutation, MutationFeatures
        ):
            raise TypeError("Strategy choices require search and mutation feature records")

    @property
    def identity(self):
        return asdict(self)


@dataclass(frozen=True)
class WorkflowFeatures:
    diagnosis: DiagnosisFeatures = field(default_factory=DiagnosisFeatures)
    mutation: MutationFeatures = field(default_factory=MutationFeatures)
    acceptance: AcceptanceFeatures = field(default_factory=AcceptanceFeatures)
    search: SearchFeatures = field(default_factory=SearchFeatures)
    choices: tuple[StrategyChoice, ...] = ()

    def __post_init__(self):
        for name, cls in (
            ("diagnosis", DiagnosisFeatures),
            ("mutation", MutationFeatures),
            ("acceptance", AcceptanceFeatures),
            ("search", SearchFeatures),
        ):
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} requires {cls.__name__}")
        if not isinstance(self.choices, tuple) or any(
            not isinstance(option, StrategyChoice) for option in self.choices
        ):
            raise TypeError("choices must be a tuple of StrategyChoice records")
        if len({option.id for option in self.options}) != len(self.options):
            raise ValueError("Strategy choice IDs must be unique")
        for feature in ("batch_sampling", "frontier_reduction"):
            if len({getattr(option.search, feature) for option in self.options}) != 1:
                raise ValueError(f"Strategy choices must retain the same {feature} for continuity")

    @property
    def options(self):
        return self.choices or (StrategyChoice("default", self.search, self.mutation),)

    @property
    def identity(self):
        return {"schema": "alphahebe.workflow-features.v1", **asdict(self)}

    @property
    def sampling(self):
        return self.options[0].search.batch_sampling

    @property
    def needs_backend(self):
        return any(
            option.search.parent_selection == "coverage"
            or option.search.batch_sampling == "epoch-shuffled"
            or option.search.frontier_reduction
            or option.search.merge
            for option in self.options
        )

    def validate(self, *, batch, component_map, revisions, scoring):
        if component_map and not self.diagnosis.component_targets:
            raise ValueError("component_map requires diagnosis.component_targets")
        if scoring.repair_weight and not self.acceptance.output_checks:
            raise ValueError("Repair scoring requires acceptance.output_checks")
        if scoring.requires_extra and not self.acceptance.extra_size:
            raise ValueError("Extra scoring requires acceptance.extra_size")
        if batch is None:
            if self.sampling != "complete":
                raise ValueError("Complete-envelope search requires complete batch_sampling")
            if self.diagnosis.evidence_page_size is not None or self.acceptance.extra_size:
                raise ValueError("Paging and extra audits require ordered batches")
            if any(
                option.search.merge
                or not option.search.frontier_reduction
                or option.mutation.component_selection != "all"
                or option.mutation.rotate_cursor
                for option in self.options
            ):
                raise ValueError(
                    "Complete-envelope search requires all components, "
                    "reduced frontier and no merge"
                )
        elif self.sampling == "complete":
            raise ValueError("Ordered batches require epoch-shuffled or seeded-shuffle sampling")
        if revisions.strategy == "sequential-repair":
            if batch is None or any(option.search.merge for option in self.options):
                raise ValueError(
                    "sequential-repair requires ordered training batches and use_merge=False"
                )
            if scoring.requires_extra and (
                self.acceptance.extra_size < 1
                or len(set(batch.train_ids)) <= batch.reflection_minibatch_size
            ):
                raise ValueError("Configured extra scoring requires extra audit tasks")


def _record(cls, value, label, defaults=None):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    unknown = set(value) - {item.name for item in fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {label} fields: {', '.join(sorted(unknown))}")
    return cls(**{**(defaults or {}), **value})


def parse_features(value):
    """Parse only declared data, without importing a policy backend or task."""
    if not isinstance(value, dict):
        raise ValueError("strategies must be a mapping")
    unknown = set(value) - {"diagnosis", "mutation", "acceptance", "search", "choices"}
    if unknown:
        raise ValueError(f"Unknown strategies fields: {', '.join(sorted(unknown))}")
    diagnosis = _record(DiagnosisFeatures, value.get("diagnosis", {}), "diagnosis")
    mutation = _record(MutationFeatures, value.get("mutation", {}), "mutation")
    acceptance = _record(AcceptanceFeatures, value.get("acceptance", {}), "acceptance")
    search = _record(SearchFeatures, value.get("search", {}), "search")
    choices = value.get("choices", [])
    if not isinstance(choices, list):
        raise ValueError("strategies.choices must be a list")
    parsed = []
    for option in choices:
        if (
            not isinstance(option, dict)
            or set(option) - {"id", "search", "mutation"}
            or "id" not in option
        ):
            raise ValueError(
                "Each strategy choice requires id and optional search/mutation features"
            )
        parsed.append(
            StrategyChoice(
                option["id"],
                _record(SearchFeatures, option.get("search", {}), "choice.search", asdict(search)),
                _record(
                    MutationFeatures,
                    option.get("mutation", {}),
                    "choice.mutation",
                    asdict(mutation),
                ),
            )
        )
    return WorkflowFeatures(diagnosis, mutation, acceptance, search, tuple(parsed))

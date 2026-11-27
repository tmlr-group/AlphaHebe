"""One-time legacy input expansion; runtime dispatch never uses method names."""

from dataclasses import dataclass

from alphahebe.optimization.lifecycle.strategies import (
    AcceptanceFeatures,
    DiagnosisFeatures,
    MutationFeatures,
    SearchFeatures,
    StrategyChoice,
    WorkflowFeatures,
)


@dataclass(frozen=True)
class GEPASearchConfig:
    train_ids: tuple[str, ...]
    selection_ids: tuple[str, ...]
    reflection_minibatch_size: int = 3
    module_selector: str = "round_robin"
    use_merge: bool = True
    max_merge_invocations: int = 5
    merge_val_overlap_floor: int = 5
    perfect_score: float | None = None
    skip_perfect_score: bool = False
    max_iterations: int | None = None
    reflection_evidence_page_size: int | None = None
    preservation_batch_size: int = 0

    def __post_init__(self):
        if type(self.preservation_batch_size) is not int or self.preservation_batch_size < 0:
            raise ValueError("preservation_batch_size must be a nonnegative integer")
        if self.max_iterations is not None and (
            type(self.max_iterations) is not int or self.max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer or None")
        if self.reflection_evidence_page_size is not None and (
            type(self.reflection_evidence_page_size) is not int
            or self.reflection_evidence_page_size < 1
        ):
            raise ValueError("reflection_evidence_page_size must be a positive integer or None")
        from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig

        BatchSearchConfig(**self.batch_data())
        if self.module_selector not in {"round_robin", "all"}:
            raise ValueError("module_selector must be round_robin or all")
        if type(self.use_merge) is not bool:
            raise TypeError("use_merge must be a boolean")

    def batch_data(self):
        from dataclasses import fields

        from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig

        return {item.name: getattr(self, item.name) for item in fields(BatchSearchConfig)}


def compile_legacy(method, config=None):
    if method not in {"gepa", "meta-harness", "auto"}:
        raise ValueError("Agent method must be gepa, meta-harness or auto")
    if config is not None and not isinstance(config, GEPASearchConfig):
        raise ValueError("gepa_config requires GEPASearchConfig")
    if method == "meta-harness" and config is not None and config.use_merge:
        raise ValueError("Meta-Harness ordered search requires use_merge=False")
    sampling = (
        "complete"
        if config is None
        else ("seeded-shuffle" if method == "meta-harness" else "epoch-shuffled")
    )
    reduced = config is None or method != "meta-harness"
    component = "all" if config is None else config.module_selector
    rotate = config is not None and config.module_selector == "round_robin"
    merge = bool(config and config.use_merge)
    covered = StrategyChoice(
        "coverage",
        SearchFeatures("coverage", sampling, reduced, "strict-improvement", merge),
        MutationFeatures(component, rotate),
    )
    agent = StrategyChoice(
        "agent",
        SearchFeatures("agent", sampling, reduced, "exploration", False),
        MutationFeatures("all", rotate),
    )
    choices = (
        (covered, agent) if method == "auto" else ((covered,) if method == "gepa" else (agent,))
    )
    features = WorkflowFeatures(
        DiagnosisFeatures(
            evidence_page_size=config.reflection_evidence_page_size if config else None
        ),
        choices[0].mutation,
        AcceptanceFeatures(extra_size=config.preservation_batch_size if config else 0),
        choices[0].search,
        choices,
    )
    batch = None
    if config is not None:
        from alphahebe.optimization.lifecycle.selection.batched import BatchSearchConfig

        batch = BatchSearchConfig(**config.batch_data())
    return features, batch

"""CoDaPO options for an explicitly selected model training recipe."""

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CoDaPOConfig:
    percentile: float = 0.75
    repeat_count: int = 4
    weight_offset: float = 0.1

    def __post_init__(self):
        if type(self.percentile) not in (float, int) or not 0 < self.percentile < 1:
            raise ValueError("codapo.percentile must be in (0, 1)")
        if type(self.repeat_count) is not int or self.repeat_count < 1:
            raise ValueError("codapo.repeat_count must be a positive integer")
        if (
            type(self.weight_offset) not in (float, int)
            or not math.isfinite(self.weight_offset)
            or self.weight_offset < 0
        ):
            raise ValueError("codapo.weight_offset must be finite and nonnegative")

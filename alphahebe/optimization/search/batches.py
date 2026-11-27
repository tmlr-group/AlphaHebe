"""Authorized example selections for measured search, never final promotion."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchBatch:
    split: str
    example_ids: tuple[str, ...]

    def __post_init__(self):
        if self.split not in {"train", "selection"}:
            raise ValueError("Search split must be train or selection")
        if not isinstance(self.example_ids, tuple) or not self.example_ids:
            raise ValueError("A batch requires a nonempty tuple of example IDs")
        if any(not isinstance(x, str) or not x for x in self.example_ids):
            raise ValueError("Example IDs must be nonempty strings")

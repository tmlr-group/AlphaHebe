"""Budgeted candidate measurements for a single owned search arm."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from alphahebe._internal.json_file import write_json


class CandidateMeasurements:
    """Reuse receipts by candidate key and keep their original evaluation order.

    A resumable arm supplies its saved entries and a writer that reserves new
    slots before evaluation. The evaluator owns recovery of work in each slot.
    A fresh-only arm counts a slot once its public receipt has been written.
    """

    def __init__(
        self,
        root: Path,
        *,
        limit: int,
        budget_error: str,
        entries: Iterable[str] = (),
        save_entries: Callable[[list[str]], None] | None = None,
    ) -> None:
        self._root = root
        self._limit = limit
        self._budget_error = budget_error
        self._entries = list(entries)
        self._save_entries = save_entries
        self._receipts: dict[str, dict] = {}

    def read(self, key: str, evaluate: Callable[[Path, int], dict]) -> dict:
        if key in self._receipts:
            return self._receipts[key]

        if key in self._entries:
            index = self._entries.index(key)
        else:
            index = len(self._entries)
            if index >= self._limit:
                raise RuntimeError(self._budget_error)
            if self._save_entries is not None:
                entries = [*self._entries, key]
                self._save_entries(entries)
                self._entries = entries

        root = self._root / f"measurement-{index:02d}"
        receipt = evaluate(root, index)
        write_json(root / "public.json", receipt)
        self._receipts[key] = receipt
        if self._save_entries is None:
            self._entries.append(key)
        return receipt

    def seen(self, key: str) -> bool:
        return key in self._receipts

    def finished(self) -> list[dict]:
        return [self._receipts[key] for key in self._entries]

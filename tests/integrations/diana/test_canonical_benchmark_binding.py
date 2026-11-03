"""Migrated evaluator names cannot be rebound by a consumer plugin."""

import pytest

from alphahebe.integrations.diana.worker import (
    _canonical_benchmark_bindings,
    _require_canonical_bindings,
)


@pytest.mark.parametrize(
    "name", ["hle_verified", "ale_bench", "evox_problems", "circle_packing_container"]
)
def test_canonical_provider_is_required_after_plugin_import(name, monkeypatch):
    bindings = _canonical_benchmark_bindings({"scorer_name": name})
    _require_canonical_bindings(bindings)
    registry, key, expected = bindings[0]
    assert expected.__module__ == "alphadiana.benchmarks." + name
    monkeypatch.setitem(registry._registry, key, type("ForeignScorer", (), {}))
    with pytest.raises(ValueError, match="verified Diana provider"):
        _require_canonical_bindings(bindings)


def test_canonical_scorer_cannot_be_selected_as_a_benchmark():
    with pytest.raises(ValueError, match="does not implement benchmark_name"):
        _canonical_benchmark_bindings({"benchmark_name": "circle_packing_container"})

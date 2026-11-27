"""Migrated evaluator names cannot be rebound by a consumer plugin."""

from importlib import import_module

import pytest

from alphahebe.integrations.diana.runtime.worker import (
    _canonical_benchmark_bindings,
    _require_canonical_bindings,
)


@pytest.mark.parametrize(
    ("name", "provider_module", "benchmark_class", "scorer_class"),
    [
        ("hle_verified", "hle.verified", "HLEVerifiedBenchmark", "HLEVerifiedScorer"),
        ("ale_bench", "ale.ale_bench", "ALEBenchBenchmark", "ALEBenchScorer"),
        ("evox_problems", "evox.problems", "EvoXProblemsBenchmark", "EvoXProblemsScorer"),
        ("frontier_cs", "frontier_cs", "FrontierCSBenchmark", "FrontierCSScorer"),
        ("sky_harbor", "sky_harbor", "SkyHarborBenchmark", "SkyHarborScorer"),
        (
            "circle_packing_container",
            "circle_packing_container",
            None,
            "CirclePackingContainerScorer",
        ),
    ],
)
def test_canonical_provider_is_required_after_plugin_import(
    name, provider_module, benchmark_class, scorer_class, monkeypatch
):
    provider = import_module(f"alphadiana.benchmarks.{provider_module}")
    public_module = import_module(f"alphadiana.benchmarks.{name}")
    native = {"scorer_name": name}
    exports = [scorer_class]
    if benchmark_class is not None:
        native["benchmark_name"] = name
        exports.insert(0, benchmark_class)

    bindings = _canonical_benchmark_bindings(native)
    _require_canonical_bindings(bindings)
    for (registry, key, expected), class_name in zip(bindings, exports, strict=True):
        assert expected is getattr(provider, class_name)
        assert expected is getattr(public_module, class_name)
        with monkeypatch.context() as plugin:
            plugin.setitem(registry._registry, key, type("ForeignProvider", (), {}))
            with pytest.raises(ValueError, match="verified Diana provider"):
                _require_canonical_bindings(bindings)


def test_canonical_scorer_cannot_be_selected_as_a_benchmark():
    with pytest.raises(ValueError, match="does not implement benchmark_name"):
        _canonical_benchmark_bindings({"benchmark_name": "circle_packing_container"})

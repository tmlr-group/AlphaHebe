"""Current Diana module locations retain canonical provider identity checks."""

from importlib import import_module

import pytest

from alphahebe.integrations.diana.runtime.worker import (
    _bind_evox_evaluator,
    _canonical_benchmark_bindings,
    _require_canonical_bindings,
)
from alphahebe.workflows.baselines.config import BENCHMARK_PLUGINS


@pytest.mark.parametrize(
    ("name", "module", "benchmark", "scorer"),
    [
        ("hle_verified", "hle.verified", "HLEVerifiedBenchmark", "HLEVerifiedScorer"),
        ("ale_bench", "ale.ale_bench", "ALEBenchBenchmark", "ALEBenchScorer"),
        ("evox_problems", "skydiscover.problems", "EvoXProblemsBenchmark", "EvoXProblemsScorer"),
        ("frontier_cs", "skydiscover.frontier_cs", "FrontierCSBenchmark", "FrontierCSScorer"),
        ("sky_harbor", "harbor_single_file", "SkyHarborBenchmark", "SkyHarborScorer"),
        (
            "circle_packing_container",
            "skydiscover.circle_packing_container",
            None,
            "CirclePackingContainerScorer",
        ),
    ],
)
def test_current_provider_locations_and_foreign_registration_rejection(
    name, module, benchmark, scorer, monkeypatch
):
    qualified = f"alphadiana.benchmarks.{module}"
    provider = import_module(qualified)
    native = {"scorer_name": name}
    names = [scorer]
    if benchmark is not None:
        native["benchmark_name"] = name
        names.insert(0, benchmark)
        assert BENCHMARK_PLUGINS[name] == qualified
    bindings = _canonical_benchmark_bindings(native)
    _require_canonical_bindings(bindings)
    for (registry, key, expected), class_name in zip(bindings, names, strict=True):
        assert expected is getattr(provider, class_name)
        assert expected.__module__ == qualified
        with monkeypatch.context() as plugin:
            plugin.setitem(registry._registry, key, type("ForeignProvider", (), {}))
            with pytest.raises(ValueError, match="verified Diana provider"):
                _require_canonical_bindings(bindings)


def test_native_evaluator_uses_current_diana_module_without_changing_ids(tmp_path):
    native = {"benchmark_name": "evox_native", "scorer_name": "evox_native"}
    _bind_evox_evaluator(native, tmp_path / "traces")
    assert native == {
        "benchmark_name": "evox_native",
        "scorer_name": "evox_native",
        "scorer_config": {"control_root": str(tmp_path / "native-processes")},
    }


def test_current_native_workflow_can_import_its_benchmark():
    workflow = import_module("alphahebe.workflows.fixed.tasks.pi_native_program")
    provider = import_module("alphadiana.benchmarks.skydiscover.benchmark")
    assert workflow.EvoXNativeBenchmark is provider.EvoXNativeBenchmark

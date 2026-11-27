"""External scoring and input boundaries for the public source-module fixture."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe.integrations.bindings.source import SourceTree
from alphahebe.integrations.diana.runtime.container_program import ContainerProgramResult


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[4] / "examples/integrations/pi_source_modules.py"
    spec = importlib.util.spec_from_file_location("source_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("claimed_value,expected_score", [(20, 1.0), (999, 0.0), (True, 0.0)])
def test_scorer_ignores_fabricated_score_and_never_exports_targets(
    example, tmp_path, claimed_value, expected_score
):
    tree = SourceTree("a" * 40, {p: t.encode() for p, t in example.SEED.items()})
    adapter = SimpleNamespace(read_config=lambda _: tree)
    calls = []

    class Runner:
        identity = {"fixture": True}

        def run(self, files, **kwargs):
            calls.append((files, kwargs))
            return ContainerProgramResult(
                {"value": claimed_value, "score": 9999, "trace": ["fabricated"]},
                None,
                "container",
                "image",
                0.1,
            )

    collector = example.Collect(adapter, Runner(), example.TRAIN[:1], tmp_path)
    measured = collector.collect(SimpleNamespace(artifact_digest="candidate"), "trial")
    assert measured.score == expected_score
    assert calls[0][1]["public_input"] == example.TRAIN[0]
    assert set(calls[0][1]["public_input"]) == {"start", "steps"}
    assert set(calls[0][0]) == {"main.py", "workflow.py", "tools.py"}
    assert collector.feedback(measured)["observations"][0]["expected"] == 20


def test_candidate_execution_error_is_not_zero_or_success(example, tmp_path):
    adapter = SimpleNamespace(read_config=lambda _: SourceTree("a" * 40, {"main.py": b""}))
    runner = SimpleNamespace(
        identity={}, run=lambda *a, **k: ContainerProgramResult(None, "failed", "c", "i", 0.1)
    )
    collector = example.Collect(adapter, runner, example.TRAIN[:1], tmp_path)
    with pytest.raises(RuntimeError, match="failed"):
        collector.collect(SimpleNamespace(artifact_digest="candidate"), "trial")
    assert not collector.records

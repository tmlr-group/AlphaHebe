"""The native recipe retains its task authority and reaches the shared optimizer."""

import copy
from types import SimpleNamespace

import pytest
import yaml

from alphahebe.integrations.diana.benchmarks import native_circle
from alphahebe.workflows.baselines.dispatch import prepare_plan
from alphahebe.workflows.baselines.unified import compile_config
from tests.contracts.test_text_example_layout import MATH, capture
from tests.contracts.test_text_example_layout import upstream as upstream


@pytest.fixture
def benchmark(monkeypatch):
    from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark

    def load_tasks(self, config):
        return [
            SimpleNamespace(
                metadata={
                    "native_task": {
                        "id": native_circle.TASK,
                        "source_revision": native_circle.REVISION,
                        "authority": config["authority"],
                        "evaluator_sha256": "a" * 64,
                    }
                }
            )
        ]

    monkeypatch.setattr(EvoXNativeBenchmark, "load_tasks", load_tasks)


@pytest.fixture
def envelopes():
    return {
        authority: {
            "benchmark_name": "evox_native",
            "scorer_name": "evox_native",
            "benchmark_config": {
                "catalog": "/explicit/catalog.json",
                "task_id": native_circle.TASK,
                "authority": authority,
            },
            "scorer_config": {"native": {"python": "/explicit/python"}},
        }
        for authority in ("search", "promotion")
    }


def test_actual_native_shell_compiles_into_declared_budgets(tmp_path, upstream, benchmark):
    data = capture(
        MATH / "circle_packing/run_native_gepa.sh",
        tmp_path,
        upstream,
        "run",
        NATIVE_CATALOG="/explicit/catalog.json",
        NATIVE_PYTHON="/explicit/python",
        MODEL="local-qwen",
        OPENAI_BASE_URL="http://127.0.0.1:18562/v1",
    )
    from tests.contracts.test_text_example_layout import load_cli

    cli = load_cli()
    args = data["argv"]
    values = [args[i + 1] for i, arg in enumerate(args) if arg == "--set"]
    plan = compile_config(
        yaml.safe_load(data["recipe"]), base_dir=tmp_path, overrides=cli._overrides(values)
    )
    route, config = prepare_plan(plan)
    assert route == "native"
    assert config["artifact"]["agent"]["name"] == "native_code"
    assert config["artifact"]["agent"]["config"]["model"] == "local-qwen"
    assert config["optimizer"]["steps"] == 2
    assert config["max_trials"] == 12
    assert config["optimizer"]["budget"]["task_calls"] == 24
    assert config["optimizer"]["budget"]["max_tokens"] == 8192
    for authority in ("search", "promotion"):
        assert config[authority]["configuration"]["benchmark_config"]["authority"] == authority
        assert config[authority]["configuration"]["scorer_name"] == "evox_native"


@pytest.mark.parametrize(
    "change", ["authority", "task", "scorer", "runtime", "revision", "binding"]
)
def test_native_recipe_rejects_changed_measurement_contract(
    benchmark, envelopes, monkeypatch, change
):
    promotion = envelopes["promotion"]
    if change == "authority":
        promotion["benchmark_config"]["authority"] = "search"
    elif change == "task":
        promotion["benchmark_config"]["task_id"] = "different-task"
    elif change == "scorer":
        promotion["scorer_name"] = "numeric"
    elif change == "runtime":
        promotion["scorer_config"]["native"]["python"] = "/other/python"
    else:
        from alphadiana.benchmarks.skydiscover.benchmark import EvoXNativeBenchmark

        original = EvoXNativeBenchmark.load_tasks

        def modified(self, config):
            result = copy.deepcopy(original(self, config))
            if config["authority"] == "promotion":
                key = "source_revision" if change == "revision" else "evaluator_sha256"
                result[0].metadata["native_task"][key] = "changed"
            return result

        monkeypatch.setattr(EvoXNativeBenchmark, "load_tasks", modified)
    with pytest.raises(ValueError):
        native_circle.validate_envelopes(envelopes["search"], promotion)


def test_unavailable_native_runtime_closes_preflight_before_dispatch(
    benchmark, envelopes, monkeypatch
):
    from alphadiana.benchmarks.skydiscover.scorer import EvoXNativeScorer

    from alphahebe.integrations.diana.runtime import provenance

    monkeypatch.setattr(provenance, "verify_runtime", lambda: None)
    closed = []

    def unavailable(self, config):
        raise RuntimeError("native sandbox unavailable")

    monkeypatch.setattr(EvoXNativeScorer, "setup", unavailable)
    monkeypatch.setattr(EvoXNativeScorer, "teardown", lambda self: closed.append(True))
    with pytest.raises(ValueError, match="runtime unavailable"):
        native_circle.preflight(envelopes["search"], envelopes["promotion"])
    assert closed == [True]


@pytest.mark.parametrize(
    "source", ["import numpy as np\nvalue = 2.635\n", "```python\nx = 42\n```", ""]
)
def test_native_code_preserves_exact_content_instead_of_extracting_a_number(monkeypatch, source):
    from alphadiana.harness.base import AgentResponse
    from alphadiana.harness.direct_llm.agent import DirectLLMAgent

    from alphahebe.integrations.diana.harnesses.native_code import NativeCodeAgent

    response = AgentResponse(answer="635", raw_output=source, metadata={"receipt": "retained"})
    monkeypatch.setattr(DirectLLMAgent, "solve", lambda self, task, sandbox=None: response)
    result = NativeCodeAgent().solve(object())
    assert result.answer == source
    assert result.raw_output == source
    assert result.metadata == response.metadata
    assert response.answer == "635"


def test_native_code_preserves_missing_answer_failure(monkeypatch):
    from alphadiana.harness.base import AgentResponse
    from alphadiana.harness.direct_llm.agent import DirectLLMAgent

    from alphahebe.integrations.diana.harnesses.native_code import NativeCodeAgent

    response = AgentResponse(
        answer=None, raw_output="partial", metadata={"timeout_scored_zero": True}
    )
    monkeypatch.setattr(DirectLLMAgent, "solve", lambda self, task, sandbox=None: response)
    assert NativeCodeAgent().solve(object()) is response

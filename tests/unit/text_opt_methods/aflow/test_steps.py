"""Official AFlow components retain tree lineage, scores and selection semantics."""

import asyncio
import json
import os

import pytest

from alphahebe.text_opt_methods.aflow.contracts import AFlowTrialResult
from alphahebe.text_opt_methods.aflow.search import run_aflow_search
from alphahebe.text_opt_methods.aflow.steps import AFlowSteps
from tests.unit.text_opt_methods.aflow.test_provider_neutral import _Artifact, _ArtifactAdapter


@pytest.fixture
def upstream_root():
    root = os.environ.get("ALPHAHEBE_AFLOW_ROOT")
    if not root:
        pytest.skip("set ALPHAHEBE_AFLOW_ROOT to the pinned official source")
    return root


def test_components_match_reference_tree_and_score_evidence(upstream_root, tmp_path):
    outputs, calls = [], []
    for mode in ("reference", "steps"):
        model_calls, evaluations = [], []

        class Model:
            def propose(self, messages, _calls=model_calls):
                _calls.append(messages)
                return (
                    "<modification>Improve text.</modification>"
                    '<graph>{"text":"better"}</graph><prompt></prompt>'
                )

        def evaluate(candidate, label, _evaluations=evaluations):
            _evaluations.append((candidate, label))
            return AFlowTrialResult(label, label, float(candidate.text == "better"))

        result = run_aflow_search(
            _Artifact("seed"),
            evaluate,
            artifact_adapter=_ArtifactAdapter(),
            aflow_root=upstream_root,
            optimizer_llm=Model(),
            workspace=tmp_path / mode,
            rounds=1,
            execution_mode=mode,
        )
        outputs.append(result)
        calls.append((model_calls, evaluations))
    reference, components = outputs
    assert reference.records == components.records
    assert reference.best_candidate == components.best_candidate == _Artifact("better")
    assert reference.best_score == components.best_score == 1
    assert calls[0][1] == calls[1][1]
    assert len(calls[0][0]) == len(calls[1][0]) == 1
    assert len(calls[0][0][0]) == 1
    assert len(calls[1][0][0]) == 2
    receipt = json.loads((components.workspace / "round_2/component-steps.json").read_text())
    assert receipt["parent"]["round"] == 1
    assert [event["phase"] for event in receipt["events"]] == [
        "parent",
        "experience",
        "proposal",
        "measured",
    ]
    assert receipt["identity"]["skills"].keys() == {"mutation/workflow-edit"}


def test_step_failure_does_not_retry_unknown_model_effect(upstream_root, tmp_path):
    calls = []

    class Model:
        def propose(self, messages):
            calls.append(messages)
            raise RuntimeError("unknown committed dispatch")

    with pytest.raises(RuntimeError, match="unknown committed dispatch"):
        run_aflow_search(
            _Artifact("seed"),
            lambda candidate, label: AFlowTrialResult(label, label, 0),
            artifact_adapter=_ArtifactAdapter(),
            aflow_root=upstream_root,
            optimizer_llm=Model(),
            workspace=tmp_path,
            rounds=2,
            execution_mode="steps",
        )
    assert len(calls) == 1


def test_stage_receipts_bind_parent_evidence_and_reject_reuse(tmp_path):
    from types import SimpleNamespace

    class Data:
        def load_results(self, path):
            return []

        def get_top_rounds(self, sample):
            return [{"round": 1, "score": 0.2}]

        def select_round(self, values):
            return values[0]

    class Graph:
        def create_round_directory(self, path, round):
            return str(tmp_path)

    owner = SimpleNamespace(
        root_path=str(tmp_path), round=2, sample=1, data_utils=Data(), graph_utils=Graph()
    )
    steps = AFlowSteps(owner, None)
    asyncio.run(steps.bootstrap())
    parent = steps.select_parent()
    parent.sample["round"] = 999
    with pytest.raises(ValueError, match="unmodified receipt"):
        steps.assemble_experience(parent)
    with pytest.raises(ValueError, match="bootstrap or a rejected proposal"):
        steps.select_parent()

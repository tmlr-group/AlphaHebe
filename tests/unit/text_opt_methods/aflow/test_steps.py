"""Official AFlow components retain tree lineage, scores and selection semantics."""

import asyncio
import json
import os

import pytest

from alphahebe.artifacts.errors import CandidateValidationError
from alphahebe.optimization.evidence import SearchTrialFeedback
from alphahebe.optimization.lifecycle.contracts import TrialBudget
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from alphahebe.optimization.methods.text.aflow.contracts import AFlowTrialResult
from alphahebe.optimization.methods.text.aflow.optimizer import AFlowWorkflowOptimizer
from alphahebe.optimization.methods.text.aflow.search import run_aflow_search
from alphahebe.optimization.methods.text.aflow.steps import AFlowSteps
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


@pytest.mark.parametrize("measured_child", [True, False])
def test_step_rejections_use_rounds_without_scoring(upstream_root, tmp_path, measured_child):
    def proposal(text):
        return (
            f"<modification>Try {text}.</modification>"
            f'<graph>{{"text":"{text}"}}</graph><prompt></prompt>'
        )

    class Model:
        replies = iter(
            (
                "malformed response",
                proposal("blocked"),
                proposal("better") if measured_child else "also malformed",
            )
        )
        calls = 0

        def propose(self, messages):
            self.calls += 1
            return next(self.replies)

    class Adapter(_ArtifactAdapter):
        def parse_artifact(self, parent, serialized):
            if json.loads(serialized)["text"] == "blocked":
                raise CandidateValidationError("Disallowed artifact change")
            return super().parse_artifact(parent, serialized)

    class Trials:
        def __init__(self):
            self.calls = []

        @property
        def trials_used(self):
            return len(self.calls)

        def run(self, candidate, *, candidate_id, **kwargs):
            self.calls.append(candidate.text)
            return SearchTrialFeedback(
                candidate_id, adapter.artifact_digest(candidate), float(candidate.text == "better")
            )

    adapter, model, trials = Adapter(), Model(), Trials()
    result = AFlowWorkflowOptimizer(
        artifact_adapter=adapter,
        aflow_root=upstream_root,
        optimizer_llm=model,
        workspace=tmp_path,
        rounds=3,
        proposal_attempt_limit=1,
        execution_mode="steps",
    ).optimize(_Artifact("seed"), budget=TrialBudget(4), run_trial=trials)
    records = result.search_record["records"]
    assert model.calls == 3
    assert [record["round_index"] for record in records] == [1, 2, 3, 4]
    assert not records[1]["scores"] and not records[2]["scores"]
    assert "proposal rejected" in records[1]["error"]
    assert "Disallowed artifact change" in records[2]["error"]
    assert trials.calls == (["seed", "better"] if measured_child else ["seed"])
    assert result.candidate_config == _Artifact("better" if measured_child else "seed")


@pytest.mark.parametrize("retry_limit", [None, 2, 1])
def test_single_proposal_handles_rejected_rounds(upstream_root, tmp_path, retry_limit):
    retry = retry_limit is not None

    class Model:
        calls = 0

        def propose(self, messages):
            self.calls += 1
            if self.calls == 1:
                return "malformed response"
            text = "blocked" if self.calls == 2 else "better"
            return (
                f"<modification>Try {text}.</modification>"
                f'<graph>{{"text":"{text}"}}</graph><prompt></prompt>'
            )

    class Adapter(_ArtifactAdapter):
        def parse_artifact(self, parent, serialized):
            if json.loads(serialized)["text"] == "blocked":
                raise CandidateValidationError("Disallowed artifact change")
            return super().parse_artifact(parent, serialized)

    evaluations = []

    def evaluate(candidate, label):
        evaluations.append(candidate.text)
        return AFlowTrialResult(label, label, float(candidate.text == "better"))

    model = Model()

    def run():
        return run_aflow_search(
            _Artifact("seed"),
            evaluate,
            artifact_adapter=Adapter(),
            aflow_root=upstream_root,
            optimizer_llm=model,
            workspace=tmp_path,
            rounds=1 if retry else 3,
            proposal_attempt_limit=1,
            execution_mode="single_proposal",
            accept_single_proposal=lambda parent, graph: (
                _Artifact(json.loads(graph)["text"]),
                None,
            ),
            retry_rejected_proposals=retry,
            max_proposal_retries=retry_limit,
        )

    if retry_limit == 1:
        with pytest.raises(OutputRetryExhausted, match="Proposer.*round 1.*2 attempts"):
            run()
        assert model.calls == 2
        assert evaluations == ["seed"]
        return
    result = run()
    assert model.calls == 3
    assert evaluations == ["seed", "better"]
    if retry:
        assert len(result.records) == 2
        assert result.records[1].parent_round == 1
        events = json.loads(
            (
                tmp_path
                / Adapter().artifact_name
                / "workflows"
                / "round_2"
                / "component-steps.json"
            ).read_text()
        )
        assert sum(event["phase"] == "parent" for event in events["events"]) == 1
        assert sum(event["phase"] == "rejected" for event in events["events"]) == 2
    else:
        assert "omitted a modification or a complete artifact" in result.records[1].error
        assert "Disallowed artifact change" in result.records[2].error
    assert result.best_candidate == _Artifact("better")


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

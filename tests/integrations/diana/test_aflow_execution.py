"""Actual pinned AFlow with private Diana execution and protected promotion."""

import copy
import json
import os

import pytest

from alphahebe.integrations.diana.optimize import run
from alphahebe.runs import RunRepository
from tests.integrations.diana.test_execution import model_endpoint as _model_endpoint

model_endpoint = _model_endpoint


def test_pinned_aflow_cli_uses_real_diana_execution_and_protected_promotion(
    tmp_path, model_endpoint
):
    """Actual upstream and Diana, with only model text supplied by local fixtures."""
    from tests.integrations.diana.test_optimization import configuration

    root = os.environ.get("ALPHAHEBE_AFLOW_ROOT")
    if not root:
        pytest.skip("set ALPHAHEBE_AFLOW_ROOT to the documented official pin")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["method"] = "aflow"
    config["max_trials"] = 2
    config["optimizer"] = {
        "root": root,
        "mutable_paths": [["config", "system_prompt"]],
        "rounds": 1,
        "validation_rounds": 1,
    }
    child = copy.deepcopy(config["artifact"]["agent"])
    child["config"]["system_prompt"] = "Perform addition"

    class ProposalModel:
        run_identity = {"provider": "deterministic-aflow-text-fixture"}

        def __init__(self):
            self.calls = []

        def propose(self, messages):
            self.calls.append(messages)
            return (
                "<modification>Improve the system prompt.</modification>"
                f"<graph>{json.dumps(child)}</graph><prompt></prompt>"
            )

    reflection = ProposalModel()
    output = tmp_path / "run"
    result = run(config, output, reflection=reflection)
    assert result["promoted"] is True
    assert result["trial_count"] == 2
    assert len(requests) == 4  # two search trials, independent incumbent/candidate promotion
    assert reflection.calls
    assert "Add 2 and 3" not in json.dumps(reflection.calls)
    assert json.loads((output / "selected/payload.bin").read_bytes()) == child
    repository = RunRepository(output / "history")
    executions = repository.list_executions("aflow")
    assert [record.envelope["authority"] for record in executions] == [
        "search",
        "search",
        "promotion",
        "promotion",
    ]
    assert all(record.status == "complete" for record in executions)
    for record in executions:
        if record.envelope["authority"] == "search":
            assert repository.load_execution_evidence(record.execution_id)["score"] in {0, 1}
        else:
            with pytest.raises(PermissionError):
                repository.load_execution_evidence(record.execution_id)
    snapshot = json.loads((output / "private/search-result.json").read_text())
    assert snapshot["search_record"]["aflow_source_digest"] == (
        "bf95dcefdd443de53313b7a13986d330a9647cbc22333853b7f183ad37d57009"
    )
    assert len(repository.list_promotions("aflow")) == 1
    before = len(requests), len(reflection.calls)
    with pytest.raises(ValueError, match="resume is not supported"):
        run(config, output, resume=True, reflection=reflection)
    assert (len(requests), len(reflection.calls)) == before

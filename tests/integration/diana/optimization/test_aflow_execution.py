"""Actual pinned AFlow with private Diana execution and protected promotion."""

import copy
import json
import os
import shutil

import pytest

from alphahebe._internal.json_file import digest, write_json
from alphahebe.integrations.diana.optimization.optimize import run
from alphahebe.optimization.methods.text.aflow.runtime import AFlowGraphUtils
from alphahebe.runs import RunRepository
from tests.integration.diana.runtime.test_execution import model_endpoint as _model_endpoint

model_endpoint = _model_endpoint


@pytest.mark.parametrize("interrupt", [False, True])
def test_pinned_aflow_cli_uses_real_diana_execution_and_protected_promotion(
    tmp_path, model_endpoint, monkeypatch, interrupt
):
    """Actual upstream and Diana, with only model text supplied by local fixtures."""
    from tests.integration.diana.optimization.test_optimization import configuration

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
    if interrupt:
        with monkeypatch.context() as patch:

            def interrupt_after_reflection(*args):
                raise KeyboardInterrupt

            patch.setattr(AFlowGraphUtils, "write_graph_files", interrupt_after_reflection)
            with pytest.raises(KeyboardInterrupt):
                run(config, output, reflection=reflection)
        assert len(requests) == len(reflection.calls) == 1
    result = run(config, output, resume=interrupt, reflection=reflection)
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
    assert run(config, output, resume=True, reflection=reflection) == result
    assert (len(requests), len(reflection.calls)) == before
    assert len(repository.list_executions("aflow")) == 4
    assert len(repository.list_promotions("aflow")) == 1
    if interrupt:
        return

    changed = copy.deepcopy(config)
    changed["max_trials"] += 1
    with pytest.raises(ValueError, match="identity changed"):
        run(changed, output, resume=True, reflection=reflection)
    with monkeypatch.context() as patch:
        patch.setattr(
            "alphahebe.optimization.methods.text.aflow.upstream.aflow_source_digest",
            lambda root: "a" * 64,
        )
        with pytest.raises(ValueError, match="source or replay identity changed"):
            run(config, output, resume=True, reflection=reflection)

    for authority in ("method", "search", "promotion"):
        broken = tmp_path / f"pending-{authority}"
        shutil.copytree(output, broken)
        path = broken / "private" / f"{authority}-calls.json"
        state = json.loads(path.read_text())["state"]
        state.pop("terminal", None)
        state["calls"][-1]["status"] = "pending"
        state["calls"][-1].pop("result")
        write_json(path, {"state": state, "digest": digest(state)})
        receipts = path.with_name(f"{path.stem}-receipts")
        if receipts.exists():
            shutil.rmtree(receipts)
        with pytest.raises(RuntimeError, match="dispatch is unresolved"):
            run(config, broken, resume=True, reflection=reflection)
    assert (len(requests), len(reflection.calls)) == before

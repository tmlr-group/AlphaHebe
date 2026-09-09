"""Real pinned GEPA/Diana, cached restart, independent gate and process replay."""

import copy
import json
import subprocess
import sys

import pytest

from alphahebe.integrations.diana.optimize import run
from alphahebe.runs import RunRepository
from tests.integrations.diana.test_execution import material
from tests.integrations.diana.test_execution import model_endpoint as _model_endpoint

model_endpoint = _model_endpoint


class Reflection:
    run_identity = {"provider": "deterministic-reflection-fixture"}

    def __init__(self):
        self.calls = []

    def propose(self, messages):
        self.calls.append(messages)
        return "```Perform addition```"


def configuration(endpoint):
    def evaluation(task, problem):
        return {
            "configuration": {
                "benchmark_name": "custom",
                "scorer_name": "exact_match",
                "task_retries": 0,
                "benchmark_config": {"problems": [{"id": task, "problem": problem, "answer": "5"}]},
            }
        }

    return {
        "method": "gepa",
        "artifact": {"kind": "configuration", "agent": material(endpoint)},
        "search": evaluation("train", "Add 1 and 4"),
        "promotion": evaluation("heldout", "Add 2 and 3"),
        "optimizer": {
            "steps": 1,
            "budget": {"task_calls": 6, "verify_calls": 6, "reflection_calls": 4},
        },
        "max_trials": 6,
    }


@pytest.mark.parametrize("strategy", ["standard", "combee"])
def test_gepa_real_backend_diana_gate_resume_and_replay(tmp_path, model_endpoint, strategy):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["optimizer"]["engine"] = {"reflection_strategy": strategy}
    if strategy == "combee":
        config["optimizer"]["engine"]["combee"] = {
            "duplication_factor": 1,
            "batch_reflection": False,
            "require_concurrent_transport": False,
        }
    model = Reflection()
    output = tmp_path / "run"
    result = run(config, output, reflection=model)
    assert result["promoted"]
    repository = RunRepository(output / "history")
    n_executions, n_requests, n_reflections = (
        len(repository.list_executions("gepa")),
        len(requests),
        len(model.calls),
    )
    assert n_requests >= 3 and n_reflections >= 1
    reflection_text = json.dumps(model.calls)
    assert "Add 2 and 3" not in reflection_text
    assert '"ground_truth"' not in reflection_text
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests and len(model.calls) == n_reflections
    assert len(repository.list_executions("gepa")) == n_executions
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphahebe.integrations.diana.replay",
            str(repository.root),
            result["selected_execution"],
            str(output / "private/promotion.json"),
            "--output",
            str(tmp_path / "replay"),
            "--key",
            "selected-replay",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert replay.returncode == 0, replay.stderr
    assert json.loads(replay.stdout)["status"] == "complete"
    changed = copy.deepcopy(config)
    changed["max_trials"] += 1
    with pytest.raises(Exception, match="idempotency|identity|different|conflict"):
        run(changed, output, resume=True, reflection=model)


def test_split_overlap_rejected_before_output_creation(tmp_path):
    config = configuration("http://unused")
    config["promotion"] = copy.deepcopy(config["search"])
    with pytest.raises(ValueError, match="disjoint"):
        run(config, tmp_path / "absent", reflection=Reflection())
    assert not (tmp_path / "absent").exists()


def test_unchanged_gepa_winner_gets_heldout_evidence_and_can_resume(tmp_path, model_endpoint):
    pytest.importorskip("gepa")
    endpoint, requests = model_endpoint
    config = configuration(endpoint)
    config["optimizer"]["steps"] = 0
    model = Reflection()
    output = tmp_path / "unchanged"
    result = run(config, output, reflection=model)
    assert not result["promoted"] and result["reason"] == "no_change"
    assert result["selected_execution"]
    n_requests = len(requests)
    assert run(config, output, resume=True, reflection=model) == result
    assert len(requests) == n_requests and not model.calls

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from alphahebe.integrations.diana.optimization.engineering import (
    prepare_engineering,
    run_engineering,
)
from alphahebe.optimization.methods.text.meta_harness.contracts import CodeProposal
from alphahebe.workflows.baselines.dispatch import prepare_plan
from alphahebe.workflows.baselines.unified import compile_config


def configuration(method="meta_harness"):
    def envelope(ids):
        return {
            "configuration": {
                "benchmark_name": "terminal_bench2",
                "scorer_name": "terminal_bench2",
                "benchmark_config": {"task_ids": ids},
                "num_samples": 1,
            }
        }

    return {
        "schema": "alphahebe.baseline-unified.v1",
        "method": method,
        "mode": "optimization",
        "target": {"harness": "terminus2", "runtime": "diana", "version": "2", "config": {}},
        "artifact": (
            {"kind": "skill", "skill": {"name": "engineering-solver", "instructions": "start"}}
            if method == "skillopt"
            else {"kind": "prompt", "prompt": "start"}
        ),
        "internal_models": {
            "proposer": {
                "kind": "codex",
                "model": "gpt-6.1-terra",
                "base_url": "https://example.com/v1",
                "api_key_env": "PROPOSER_API_KEY",
            }
        },
        "optimizer": {"objective": "Improve reusable solving guidance"},
        "search": {"iterations": 6},
        "measurement": {
            "engineering": {
                "train": envelope(["a", "b"]),
                "validation": envelope(["v"]),
                "test": envelope(["t"]),
                "batch_size": 1,
                "epochs": 3,
                "seed": 0,
            }
        },
    }


def test_public_compiler_and_split_validation():
    config = configuration()
    route, prepared = prepare_plan(compile_config(config))
    assert route == "engineering"
    assert prepared["candidate_slots"] == 6
    config["measurement"]["engineering"]["test"]["configuration"]["benchmark_config"][
        "task_ids"
    ] = ["a"]
    with pytest.raises(ValueError, match="disjoint"):
        prepare_engineering(compile_config(config))


@pytest.mark.parametrize("method", ["meta_harness", "tthe_frozen"])
def test_six_slots_and_frozen_selection_without_test_feedback(tmp_path, method):
    prepared = prepare_engineering(compile_config(configuration(method)))
    requests, executions = [], []

    def evaluate(agent, envelope, ids, label):
        executions.append((agent["config"]["system_prompt"], list(ids), label))
        score = 10 if agent["config"]["system_prompt"] == "edit-2" else 1
        return {
            "status": "complete",
            "score": score,
            "cost": {},
            "feedback": {
                "traces": [
                    {
                        "trajectory": [{"role": "assistant", "content": "trace"}],
                        "score": 999,
                        "predicted": "private-label",
                    }
                ]
            },
        }

    def propose(request):
        requests.append(asdict(request))
        parent = next(iter(request.population))
        return CodeProposal(parent, {"candidate.txt": f"edit-{request.iteration}"}, "change", {})

    result = run_engineering(
        prepared, tmp_path / "run", evaluate=evaluate, proposer=SimpleNamespace(propose=propose)
    )
    assert result["new_candidates"] == 6
    assert len([x for x in executions if x[2].endswith("-train")]) == 6
    assert len([x for x in executions if x[2].endswith("-val")]) == 7
    assert executions[-1] == ("edit-2", ["t"], "frozen-test")
    assert (tmp_path / "run" / "frozen.json").is_file()
    if method == "tthe_frozen":
        assert all("private-label" not in str(r) and "999" not in str(r) for r in requests)
        assert all(len(r["population"]) == 1 for r in requests)
        assert executions[-2][0] == "edit-6"
    with pytest.raises(FileExistsError):
        run_engineering(prepared, tmp_path / "run", evaluate=evaluate)


def test_duplicate_proposals_consume_slots(tmp_path):
    prepared = prepare_engineering(compile_config(configuration()))
    calls = []

    def evaluate(agent, envelope, ids, label):
        calls.append(label)
        return {"status": "complete", "score": 1, "cost": {}, "feedback": {"traces": []}}

    proposer = SimpleNamespace(
        propose=lambda request: CodeProposal("baseline", {"candidate.txt": "start"}, "same", {})
    )
    result = run_engineering(prepared, tmp_path / "run", evaluate=evaluate, proposer=proposer)
    assert result["new_candidates"] == 0
    assert sum(x.endswith("-val") for x in calls) == 1
    assert sum(x.endswith("-train") for x in calls) == 6


def test_fixed_only_runs_test(tmp_path):
    raw = configuration("none")
    raw.pop("optimizer")
    raw.pop("internal_models")
    raw.pop("search")
    prepared = prepare_engineering(compile_config(raw))
    assert prepared["schedule"]["test"]["imports"] == (
        "alphadiana.benchmarks.terminal_bench2.benchmark",
    )
    assert "docker_image" in prepared["schedule"]["test"]["public_metadata_keys"]
    calls = []

    def evaluate(agent, envelope, ids, label):
        calls.append(label)
        return {"status": "complete", "score": 1, "cost": {}, "feedback": {}}

    run_engineering(prepared, tmp_path / "run", evaluate=evaluate)
    assert calls == ["frozen-test"]


def test_fixed_engineering_allows_explicit_source_snapshot():
    raw = configuration("none")
    raw.pop("optimizer")
    raw.pop("internal_models")
    raw.pop("search")
    for split in ("train", "validation", "test"):
        raw["measurement"]["engineering"][split]["provenance_mode"] = "source_snapshot"
    prepared = prepare_engineering(compile_config(raw))
    assert prepared["schedule"]["test"]["provenance_mode"] == "source_snapshot"


@pytest.mark.parametrize("method", ["gepa", "ahe", "autosaddler", "rrsi"])
def test_additional_engineering_method_policies(tmp_path, method):
    prepared = prepare_engineering(compile_config(configuration(method)))
    executions = []

    def evaluate(agent, envelope, ids, label):
        executions.append((agent["config"]["system_prompt"], list(ids), label))
        return {
            "status": "complete",
            "score": 10 if agent["config"]["system_prompt"] != "start" else 1,
            "cost": {"wall_seconds": 1},
            "feedback": {"traces": []},
        }

    proposer = SimpleNamespace(
        propose=lambda request: CodeProposal(
            next(iter(request.population)),
            {"candidate.txt": f"edit-{request.iteration}"},
            "change",
            {},
        )
    )
    result = run_engineering(
        prepared,
        tmp_path / "run",
        evaluate=evaluate,
        proposer=proposer,
    )

    expected_reruns = {"autosaddler": 6, "rrsi": 12}.get(method, 0)
    reruns = [label for _, _, label in executions if "-train-rerun" in label]
    assert len(reruns) == expected_reruns
    assert result["new_candidates"] == 6
    assert executions[-1][2] == "frozen-test"
    # The second batch must use the validation winner from the first batch.
    train = [prompt for prompt, _, label in executions if label.endswith("-train")]
    assert train[:2] == ["start", "edit-1"]


def test_full_skillopt_prepares_reviews_and_gated_memory():
    raw = configuration("skillopt")
    raw["optimizer"]["engine"] = {
        "execution_mode": "reference",
        "num_epochs": 3,
        "use_slow_update": True,
        "slow_update_samples": 6,
        "slow_update_gate_with_selection": True,
        "use_meta_skill": True,
    }
    prepared = prepare_engineering(compile_config(raw))
    assert prepared["candidate_slots"] == 6
    assert prepared["skillopt_engine"] == raw["optimizer"]["engine"]
    raw["optimizer"]["engine"]["use_meta_skill"] = False
    with pytest.raises(ValueError, match="optimizer memory"):
        prepare_engineering(compile_config(raw))


def test_full_skillopt_requires_codex():
    raw = configuration("skillopt")
    raw["internal_models"]["proposer"]["kind"] = "structured_chat"
    with pytest.raises(ValueError, match="requires Codex"):
        prepare_engineering(compile_config(raw))


def test_full_skillopt_requires_explicit_engine_schedule():
    with pytest.raises(ValueError, match="requires engine settings"):
        prepare_engineering(compile_config(configuration("skillopt")))


def test_full_skillopt_runs_validation_then_exact_frozen_test(tmp_path):
    raw = configuration("skillopt")
    raw["optimizer"]["engine"] = {
        "execution_mode": "reference",
        "num_epochs": 3,
        "use_slow_update": True,
        "slow_update_samples": 6,
        "slow_update_gate_with_selection": True,
        "use_meta_skill": True,
    }
    prepared = prepare_engineering(compile_config(raw))
    executions = []

    def evaluate(agent, envelope, ids, label):
        executions.append((agent["config"]["system_prompt"], list(ids), label))
        return {"status": "complete", "score": 1.0, "cost": {"samples": 1}, "feedback": {}}

    def optimize(**kwargs):
        sampler = kwargs["task_llm"]
        sampler.sample("candidate guidance", kwargs["trainset"][0]["problem"])
        return "candidate guidance", {
            "skillopt_summary": {
                "best_step": 4,
                "total_steps": 6,
                "total_skips": 1,
            }
        }

    result = run_engineering(
        prepared,
        tmp_path / "run",
        evaluate=evaluate,
        skillopt_optimizer=optimize,
        skillopt_reflection=SimpleNamespace(run_identity={"fixture": True}),
    )
    assert executions[0] == ("candidate guidance", ["a"], "skillopt-train-000001-train")
    assert executions[-1] == ("candidate guidance", ["t"], "frozen-test")
    assert result["selected"] == "skillopt-step-4"
    assert result["new_candidates"] == 5
    assert (tmp_path / "run/skillopt.json").is_file()
    assert (tmp_path / "run/rollouts.json").is_file()


def test_skillopt_proposal_scope_covers_each_review_boundary():
    from contextlib import contextmanager

    from alphahebe.integrations.diana.optimization.engineering_skillopt import (
        SkillOptProposalScopes,
    )

    events = []

    class Reflection:
        @contextmanager
        def proposal_scope(self):
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

    scopes = SkillOptProposalScopes(Reflection())
    scopes.before_rollout("/run/steps/step_0001/rollout")
    scopes.after_rollout("/run/steps/step_0001/rollout")
    scopes.begin_pending()
    assert events == ["enter"]
    scopes.before_rollout("/run/steps/step_0001/selection_eval")
    assert events == ["enter", "exit"]
    scopes.before_rollout("/run/slow_update/epoch_02/rollout_prev")
    scopes.after_rollout("/run/slow_update/epoch_02/rollout_prev")
    scopes.before_rollout("/run/slow_update/epoch_02/rollout_curr")
    scopes.after_rollout("/run/slow_update/epoch_02/rollout_curr")
    assert events == ["enter", "exit", "enter"]
    scopes.finish()
    assert events == ["enter", "exit", "enter", "exit"]


def test_unknown_schedule_and_ignored_controls_rejected():
    raw = configuration()
    raw["measurement"]["engineering"]["extra"] = 3
    with pytest.raises(ValueError, match="exactly"):
        prepare_engineering(compile_config(raw))
    raw = configuration()
    raw["search"]["max_trials"] = 99
    with pytest.raises(ValueError, match="candidate capacity"):
        prepare_engineering(compile_config(raw))
    raw = configuration()
    raw["measurement"]["engineering"]["validation"]["configuration"]["scorer_name"] = "other"
    with pytest.raises(ValueError, match="scoring"):
        prepare_engineering(compile_config(raw))


def test_incomplete_validation_is_recorded_without_test_or_replay(tmp_path):
    import json

    prepared = prepare_engineering(compile_config(configuration()))
    calls = []

    def evaluate(agent, envelope, ids, label):
        calls.append(label)
        return {"status": "failed", "score": None, "cost": {"samples": 1}, "feedback": {}}

    with pytest.raises(RuntimeError, match="Incomplete validation"):
        run_engineering(prepared, tmp_path / "run", evaluate=evaluate, proposer=object())
    assert calls == ["baseline-val"]
    ledger = json.loads((tmp_path / "run/rollouts.json").read_text())
    assert ledger[0]["status"] == "failed"
    assert ledger[0]["cost"] == {"samples": 1}
    assert not (tmp_path / "run/frozen.json").exists()


def test_public_run_and_report_freeze_before_test(tmp_path, monkeypatch):
    import json

    from alphahebe.integrations.diana.optimization import engineering
    from alphahebe.workflows.baselines.dispatch import run_plan

    raw = configuration("none")
    for key in ("optimizer", "internal_models", "search"):
        raw.pop(key)
    raw["mode"] = "baseline"
    root = tmp_path / "run"

    def measure(agent, envelope, ids, label):
        frozen = json.loads((root / "engineering/frozen.json").read_text())
        assert frozen["agent"] == agent
        assert label == "frozen-test"
        return {"status": "complete", "score": 1.0, "cost": {"samples": 1}, "feedback": {}}

    monkeypatch.setattr(engineering, "DianaMeasurement", lambda root: measure)
    result = run_plan(compile_config(raw), root)
    assert json.loads((root / "experiment.json").read_text()) == result
    assert result["result"]["selected"] == "baseline"
    import subprocess
    import sys
    from pathlib import Path

    cli = Path(__file__).resolve().parents[3] / "scripts/run_baseline.py"
    report = subprocess.check_output(
        [sys.executable, "-I", str(cli), "report", "--output", str(root)], text=True
    )
    assert json.loads(report) == result


def test_adapter_task_aliases_and_inventory_overrides_are_rejected():
    raw = configuration()
    raw["measurement"]["engineering"]["test"]["configuration"]["benchmark_config"]["task_ids"] = [
        "tb2_a"
    ]
    with pytest.raises(ValueError, match="canonical"):
        prepare_engineering(compile_config(raw))
    raw = configuration()
    raw["measurement"]["engineering"]["train"]["configuration"]["benchmark_config"]["max_tasks"] = 1
    with pytest.raises(ValueError, match="exact task inventory"):
        prepare_engineering(compile_config(raw))


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_diana_measurement_keeps_full_train_traces_and_checks_inventory(
    tmp_path, monkeypatch, split
):
    import json

    from alphahebe.integrations.diana.optimization import engineering
    from alphahebe.optimization.evidence import ExecutionCost

    received = []
    wrong_id = False

    class Executor:
        def __init__(self, root, envelope):
            self.root, self.envelope = root, envelope
            self.runtime = {"commit": "fixture"}

        def execute(self, payload, *, candidate_id):
            received.append(engineering.DianaAgentConfigCodec().load(payload))
            record = {
                "task_id": "tb2_WRONG" if wrong_id else "tb2_a",
                "sample_index": 0,
                "score": 1.0,
                "problem": "public problem",
                "ground_truth": "PRIVATE_ANSWER",
                "metadata": {"rationale": "PRIVATE_SCORER"},
                "trajectory": [
                    {"role": "user", "content": "start"},
                    {"role": "assistant", "content": "work"},
                    {"role": "tool", "content": "PUBLIC_TOOL_END"},
                ],
            }
            target = self.root / ("a" * 32)
            target.mkdir(parents=True)
            (target / "result.json").write_text(
                json.dumps({"runtime": self.runtime, "records": [record]})
            )
            return SimpleNamespace(
                status="complete",
                score=1.0,
                cost=ExecutionCost(),
                trajectory_refs=("diana://" + "a" * 32,),
                rewards=(1.0,),
            )

    monkeypatch.setattr(engineering, "DianaExecutor", Executor)
    prepared = prepare_engineering(compile_config(configuration()))
    agent = prepared["agent"]
    agent["config"]["system_prompt"] = "changed effective candidate"
    measure = engineering.DianaMeasurement(tmp_path)
    result = measure(agent, prepared["schedule"][split], ["a"], "candidate-" + split)
    assert received[0]["config"]["system_prompt"] == "changed effective candidate"
    assert "PRIVATE_ANSWER" not in str(result["feedback"])
    assert "PRIVATE_SCORER" not in str(result["feedback"])
    if split == "train":
        assert "PUBLIC_TOOL_END" in str(result["feedback"])
    else:
        assert result["feedback"] == {"traces": []}
    wrong_id = True
    with pytest.raises(ValueError, match="exact requested task inventory"):
        measure(agent, prepared["schedule"][split], ["a"], "wrong-" + split)

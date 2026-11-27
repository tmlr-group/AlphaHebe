import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from alphahebe._internal.json_file import digest
from alphahebe.optimization.lifecycle.contracts.errors import OutputRetryExhausted
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMResult
from alphahebe.optimization.methods.text.meta_harness.contracts import (
    CodeProposal,
    ProposalRejected,
)
from examples.text_opt_methods.harness_optimization.skydiscover import matched, methods
from examples.text_opt_methods.harness_optimization.skydiscover.rounds import _rounds


@pytest.mark.parametrize("script", ["sky_discover_fixed_pi.py", "sky_discover_matched.py"])
def test_sky_example_runs_directly_from_an_independent_directory(script, tmp_path):
    root = Path(__file__).resolve().parents[4]
    launcher = root / "examples/text_opt_methods/harness_optimization" / script
    result = subprocess.run(
        [sys.executable, "-I", str(launcher), "--help"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--skydiscover" in result.stdout


class Measurement:
    direction = 1
    metric = "score"
    binding = {"fixture": "skydiscover"}
    task = SimpleNamespace(task_id="circle_packing")

    def __init__(self, *, retry_solver_output=False, **_):
        self.retry = retry_solver_output

    @staticmethod
    def judge(source):
        reward = 0.8 if "seed" in source else 0.5
        return {
            "reward": reward,
            "feedback": {
                "outcome": "valid",
                "metrics": {"combined_score": reward},
                "raw_metric": reward,
            },
        }

    def measure(self, root, *, slots, prompt=None, extension=None):
        def solve(source, feedback, execution_id):
            answer = (
                f"program for {prompt or extension or 'seed'}"
                if feedback and "next_attempt" in feedback
                else None
            )
            return {"source": answer, "problem": "fixture"}

        return _rounds(
            root, self.binding, "seed", slots, solve, self.judge, retry_solver_output=self.retry
        )


class Reflection:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.messages = []

    def propose_observed_with_timeout(self, messages, *, timeout_s):
        self.messages.append(messages)
        return MessageLLMResult(next(self.outputs), "", {"physical_attempts": 1})


def test_measurement_resumes_reserved_slot_at_budget_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(matched, "OUTER_STEPS", 1)
    identity = {"fixture": "interrupted-comparison"}
    checkpoint = tmp_path / "measurements.json"
    evaluations = []

    class InterruptingMeasurement(Measurement):
        def measure(self, root, *, slots, prompt):
            entries = matched.read_json(checkpoint)["entries"]
            assert root.name == f"measurement-{entries.index(digest(prompt)):02d}"
            request = (prompt, root.name)
            evaluations.append(request)
            if prompt == "candidate" and evaluations.count(request) == 1:
                raise ConnectionError("evaluator interrupted")
            return super().measure(root, slots=slots, prompt=prompt)

    measurements = matched.Measurements(
        tmp_path, InterruptingMeasurement(retry_solver_output=True), "gepa", identity
    )
    baseline = measurements.read("seed")
    with pytest.raises(ConnectionError, match="evaluator interrupted"):
        measurements.read("candidate")
    assert matched.read_json(checkpoint) == {
        "identity": identity,
        "entries": [digest("seed"), digest("candidate")],
    }
    assert not (tmp_path / "measurement-01" / "public.json").exists()

    resumed = matched.Measurements(
        tmp_path, InterruptingMeasurement(retry_solver_output=True), "gepa", identity
    )
    assert not resumed.seen("candidate")
    with pytest.raises(RuntimeError, match="measurement budget"):
        resumed.read("fresh candidate")
    candidate = resumed.read("candidate")
    assert resumed.seen("candidate")
    assert resumed.read("candidate") == candidate
    assert resumed.read("seed") == baseline
    assert resumed.finished() == [baseline, candidate]
    assert [
        matched.read_json(tmp_path / f"measurement-{index:02d}" / "public.json")
        for index in range(2)
    ] == [baseline, candidate]
    assert evaluations == [
        ("seed", "measurement-00"),
        ("candidate", "measurement-01"),
        ("candidate", "measurement-01"),
        ("seed", "measurement-00"),
    ]


@pytest.mark.parametrize("retry_limit", [None, 2, 1])
def test_gepa_uses_same_logical_round_until_prompt_admission(monkeypatch, tmp_path, retry_limit):
    retry = retry_limit is not None
    pytest.importorskip("gepa")
    monkeypatch.setattr(matched, "SkyDiscoverMeasurement", Measurement)
    reflection = Reflection(["", "seed", *[f"candidate {i}" for i in range(5)]])
    monkeypatch.setattr(matched, "OpenAIMessageLLM", lambda **_: reflection)
    settings = {
        "solver": {"system_prompt": "seed"},
        "reflection": {},
        "seed": 0,
        "retry_solver_output": True,
        "retry_proposer_output": retry,
        **({"max_output_retries": retry_limit} if retry else {}),
    }
    args = {
        "task_id": "circle_packing",
        "method": "gepa",
        "repository": tmp_path,
        "output": tmp_path / "run",
        "settings": settings,
        "api_key": "fixture",
    }
    if retry_limit == 1:
        for _ in range(2):
            with pytest.raises(OutputRetryExhausted, match="Proposer.*2 attempts"):
                matched.run_cell(**args)
        assert len(reflection.messages) == 2
        assert not (args["output"] / "summary.json").exists()
        return
    summary = matched.run_cell(**args)
    assert summary["solves_used"] == (18 if retry else 12)
    assert summary["solver_attempts"] == summary["solves_used"] * 2
    assert len(reflection.messages) == (7 if retry else 5)
    assert summary["best"]["verdict"]["reward"] == 0.8
    details = matched.read_json(args["output"] / "method.json")
    assert details["calls"]["reflection"] == len(reflection.messages)
    traces = matched.read_json(args["output"] / "measurement-00" / "public.json")["traces"]
    assert [trace["source"] for trace in traces] == ["program for seed"] * 3
    assert matched.run_cell(**args) == summary
    assert len(reflection.messages) == (7 if retry else 5)


@pytest.mark.parametrize("retry_limit", [2, 1])
def test_meta_reuses_logical_round_after_empty_edit_and_duplicate(
    monkeypatch, tmp_path, retry_limit
):
    from alphahebe.integrations.pi import proposer as pi

    requests = []
    baseline = "seed"

    class Proposer:
        identity = {"fixture": True}

        def __init__(self, *, workspace, api_reference):
            assert api_reference == "pi"
            self.workspace = workspace

        def propose(self, request):
            requests.append(request)
            number = request.iteration
            if number == 1:
                raise ProposalRejected("no_submission", {})
            source = {2: baseline, 3: "first", 4: "first"}.get(number, f"ext-{number}")
            return CodeProposal("baseline", {"candidate.ts": source}, "edit", {})

    monkeypatch.setattr(pi, "PiCodeProposer", Proposer)
    measurement = Measurement(retry_solver_output=True)
    identity = {"retry_proposer_output": True}

    def run():
        measurements = matched.Measurements(tmp_path, measurement, "meta_harness", identity)
        details = matched._meta(
            baseline,
            measurements,
            {},
            tmp_path,
            retry_proposer_output=True,
            max_output_retries=retry_limit,
        )
        assert len(measurements.finished()) == 6
        return details

    if retry_limit == 1:
        for _ in range(2):
            with pytest.raises(OutputRetryExhausted, match="Proposer.*round 1.*2 attempts"):
                run()
        assert len(requests) == 2
        return
    details = run()
    assert details["best"] == "baseline"
    assert [
        row["candidate"] for row in details["observations"] if row["status"] == "evaluated"
    ] == [
        "baseline",
        *[f"iteration-{i:06d}" for i in range(1, 6)],
    ]
    assert [row["attempt"] for row in details["observations"] if "attempt" in row] == [1, 2, 1]
    assert len(requests) == 8
    calls = matched.read_json(tmp_path / "method-journal.json")["state"]["calls"]
    assert [call["request"]["kind"] for call in calls] == ["proposal"] * 8
    assert run() == details
    assert len(requests) == 8


@pytest.mark.parametrize("method", ["skillopt", "textgrad"])
@pytest.mark.parametrize("retry_limit", [None, 2, 1])
def test_prompt_edit_retries_are_checkpointed_without_extra_measurements(
    monkeypatch, tmp_path, method, retry_limit
):
    retry = retry_limit is not None
    settings = {
        "seed": 0,
        "retry_proposer_output": retry,
        **({"max_output_retries": retry_limit} if retry else {}),
    }
    model = Reflection(["seed", "bad\0proposal", *[f"candidate {i}" for i in range(5)]])

    def update(_current, _block, llm, *_):
        return llm.propose([{"role": "user", "content": "edit"}])

    monkeypatch.setattr(methods, f"_{method}", update)
    measurement = Measurement(retry_solver_output=True)
    identity = {"retry_proposer_output": retry}

    def run():
        measurements = matched.Measurements(tmp_path, measurement, method, identity)
        details = methods._cached_updates(method, "seed", measurements, model, settings, tmp_path)
        assert len(measurements.finished()) == (6 if retry else 5)
        return details

    if retry_limit == 1:
        for _ in range(2):
            with pytest.raises(OutputRetryExhausted, match="Proposer.*round 1.*2 attempts"):
                run()
        assert len(model.messages) == 2
        assert not (tmp_path / "outer-02").exists()
        return
    result = run()
    assert len(model.messages) == (7 if retry else 5)
    assert all(row["parent"] == digest("seed") for row in result["steps"])
    if retry:
        assert [row["attempts_used"] for row in result["steps"]] == [3, 1, 1, 1, 1]
        assert result["steps"][0]["outer_calls"] == 3
        assert "attempt 2" in model.messages[1][-1]["content"]
    assert run() == result
    assert len(model.messages) == (7 if retry else 5)


def test_fixed_pi_forwards_only_solver_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(matched, "run_fixed_pi", lambda **kwargs: kwargs)
    args = {
        "task_id": "circle_packing",
        "method": "fixed_pi",
        "repository": tmp_path,
        "output": tmp_path / "run",
        "api_key": "fixture",
    }
    settings = {"solver": {}, "retry_solver_output": True, "retry_proposer_output": False}
    assert matched.run_cell(**args, settings=settings)["retry_solver_output"] is True
    assert "retry_proposer_output" not in matched.run_cell(**args, settings=settings)
    assert matched.run_cell(**args, settings=settings)["max_output_retries"] == 10
    configured = matched.run_cell(**args, settings=settings | {"max_output_retries": 3})
    assert configured["max_output_retries"] == 3
    for invalid in (True, -1, 1.5, "3"):
        with pytest.raises(ValueError, match="max_output_retries must be a nonnegative integer"):
            matched.run_cell(**args, settings=settings | {"max_output_retries": invalid})
    assert matched.run_cell(**args, settings={"solver": {}})["retry_solver_output"] is False
    with pytest.raises(ValueError, match="retry_proposer_output must be a boolean"):
        matched.run_cell(**args, settings=settings | {"retry_proposer_output": 1})


def test_textgrad_retries_native_malformed_update(tmp_path, monkeypatch):
    pytest.importorskip("textgrad")
    monkeypatch.setattr(methods, "OUTER_STEPS", 1)
    edits = iter(["no native edit tags", "<IMPROVED_VARIABLE>revised prompt</IMPROVED_VARIABLE>"])

    class Model:
        def propose_observed_with_timeout(self, messages, *, timeout_s):
            system = messages[0]["content"]
            text = next(edits) if "<IMPROVED_VARIABLE>" in system else "Refine the guidance."
            return MessageLLMResult(text, "", {})

    settings = {"seed": 0, "retry_proposer_output": True}
    measurements = matched.Measurements(
        tmp_path, Measurement(retry_solver_output=True), "textgrad", settings
    )
    result = methods._cached_updates("textgrad", "seed", measurements, Model(), settings, tmp_path)
    assert result["steps"][0]["attempts_used"] == 2
    assert len(measurements.finished()) == 2
    first = tmp_path / "outer-01" / "attempt-0001" / "outcome.json"
    assert matched.read_json(first)["status"] == "malformed_edit"


def test_supervisor_leaves_output_retry_exhaustion_terminal(monkeypatch, tmp_path):
    from examples.text_opt_methods.harness_optimization import sky_discover_matched as cli

    task, method = "circle_packing", "gepa"
    monkeypatch.setattr(cli, "METRICS", {task: None})
    monkeypatch.setattr(cli, "METHODS", (method,))
    monkeypatch.setenv(cli.CREDENTIAL, "fixture")
    config = tmp_path / "config.json"
    config.write_text("{}")
    folder = tmp_path / task / method

    def exhausted(**_):
        raise OutputRetryExhausted("proposer", 11, logical_round=2)

    monkeypatch.setattr(cli, "run_cell", exhausted)
    assert (
        cli.main(
            [
                "run",
                "--task",
                task,
                "--method",
                method,
                "--config",
                str(config),
                "--skydiscover",
                str(tmp_path),
                "--output",
                str(folder),
            ]
        )
        == 1
    )

    def unexpected_dispatch(*_args, **_kwargs):
        pytest.fail("Supervisor redispatched a cell whose output retry budget is exhausted")

    monkeypatch.setattr(cli.subprocess, "Popen", unexpected_dispatch)
    assert cli.supervise(tmp_path, tmp_path, config) == 1
    status = cli._state(tmp_path)
    assert status["failed"] == 1
    assert status["cells"][0]["output_retry_failure"] == {
        "stage": "proposer",
        "round": 2,
        "attempts_used": 11,
    }


def test_apollo_settings_replace_only_fixed_baseline(monkeypatch, tmp_path):
    monkeypatch.setattr(matched, "run_fixed_pi", lambda **kwargs: kwargs)
    args = {
        "task_id": "circle_packing",
        "repository": tmp_path,
        "output": tmp_path / "run",
        "api_key": "fixture",
    }
    recipe = {"python": "/fixture/python", "package_sha256": "fixture"}
    settings = {"solver": {}, "apollo_pi": recipe}
    call = matched.run_cell(**args, method="fixed_apollo_pi", settings=settings)
    assert call["apollo_pi"] == recipe
    with pytest.raises(ValueError, match="Unsupported SkyDiscover method"):
        matched.run_cell(**args, method="fixed_pi", settings=settings)


def test_apollo_supervisor_records_six_methods_and_caps_live_workers(monkeypatch, tmp_path):
    from examples.text_opt_methods.harness_optimization import sky_discover_matched as cli

    task = "circle_packing"
    monkeypatch.setattr(cli, "METRICS", {task: None})
    config = tmp_path / "config.json"
    config.write_text('{"apollo_pi": {}}')
    spawned = []

    def worker(argv, **_):
        method = argv[argv.index("--method") + 1]
        spawned.append(method)
        return SimpleNamespace(pid=len(spawned), poll=lambda: None)

    def stop_after_first_batch(_):
        raise StopIteration

    monkeypatch.setattr(cli.subprocess, "Popen", worker)
    monkeypatch.setattr(cli.time, "sleep", stop_after_first_batch)
    with pytest.raises(StopIteration):
        cli.supervise(tmp_path, tmp_path, config, max_active=2)
    status = cli._state(tmp_path)
    assert spawned == ["fixed_apollo_pi", "gepa"]
    assert [cell["method"] for cell in status["cells"]] == ["fixed_apollo_pi", *matched.METHODS[1:]]
    assert [cell["status"] for cell in status["cells"]] == ["running"] * 2 + ["pending"] * 4

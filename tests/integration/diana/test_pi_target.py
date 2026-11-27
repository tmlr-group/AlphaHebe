"""Target-boundary contracts using explicitly synthetic model/session fixtures."""

import copy
import hashlib
import json
import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
from alphadiana.benchmarks.base import BenchmarkTask

from alphahebe._internal.json_file import digest
from alphahebe.integrations.diana.harnesses import pi_target as module
from alphahebe.integrations.diana.runtime.artifacts import DianaAgentConfigCodec
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession
from alphahebe.integrations.pi.target import HARNESS_SCHEMA

SOURCE = "def run_packing():\n    return [], [], 0\n"


def harness():
    return {
        "schema": HARNESS_SCHEMA,
        "system_prompt": "Write a correct program.",
        "stages": ["Solve the public problem."],
        "submit_description": "Submit complete source.",
    }


def artifact():
    return {"name": "hebe_pi_target", "version": "1", "config": {"harness": harness()}}


def config():
    return PiOptimizerConfig(
        provider="fixture", model="fixed-model", api_key_env="TEST_TARGET_KEY", timeout_seconds=10
    )


def envelope(**changes):
    return EvaluationEnvelope(
        {
            "benchmark_name": "evox_problems",
            "scorer_name": "circle_packing_container",
            "max_concurrent": 1,
            "scorer_config": {
                "container": {"image": "sha256:" + "a" * 64, "timeout_seconds": 5},
                "runtime_identity": {
                    "dependencies": {"python": "3.12", "numpy": "2.5", "scipy": "1.18"}
                },
            },
            **changes,
        },
        timeout_seconds=100,
    )


@pytest.mark.parametrize(
    "change",
    [
        lambda value: value.update(name="pi"),
        lambda value: value.update(version="2"),
        lambda value: value["config"].update(target={"model": "rogue"}),
        lambda value: value["config"]["harness"].update(model="rogue"),
        lambda value: value["config"]["harness"].update(stages=[]),
    ],
)
def test_mutable_artifact_cannot_change_runtime_or_protocol(change):
    material = artifact()
    change(material)
    with pytest.raises(ValueError):
        module.validate_target_artifact(material)


def test_target_executor_binds_identity_and_credentials_outside_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_TARGET_KEY", "secret-value-must-stay-private")
    executor = module.PiTargetDianaExecutor(
        tmp_path, envelope(), target=config(), execution_context="Fixed contract: numpy"
    )
    assert executor.target.isolate_process_group is False
    assert executor.envelope.credential_env == {"api_key": "TEST_TARGET_KEY"}
    assert executor.identity["target_session"]["model"] == "fixed-model"
    assert "secret-value" not in json.dumps(executor.identity)
    assert "target" not in module.validate_target_artifact(artifact())["config"]


def test_relative_runtime_paths_are_bound_before_worker_changes_directory(tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    worker = tmp_path / "worker"
    caller.mkdir()
    worker.mkdir()
    monkeypatch.chdir(caller)
    target = replace(config(), node="runtime/node", sdk_path=type(caller)("runtime/sdk"))
    executor = module.PiTargetDianaExecutor(
        tmp_path / "evidence", envelope(), target=target, execution_context="Fixed contract"
    )
    monkeypatch.chdir(worker)
    restored = module._load_config(module._config_record(executor.target))
    assert restored.node == str(caller / "runtime/node")
    assert restored.sdk_path == caller / "runtime/sdk"
    assert executor.identity["target_runtime_paths"] == {
        "node": restored.node,
        "sdk_path": str(restored.sdk_path),
    }


def test_json_runtime_binding_roundtrip_keeps_replay_identity_across_cwd(tmp_path, monkeypatch):
    caller = tmp_path / "caller"
    worker = tmp_path / "worker"
    caller.mkdir()
    worker.mkdir()
    monkeypatch.chdir(caller)
    target = replace(config(), node="runtime/node", sdk_path="runtime/sdk")
    original = module.PiTargetDianaExecutor(
        tmp_path / "original", envelope(), target=target, execution_context="Fixed contract"
    )
    # This is the CLI replay path: JSON turns all Path values into strings,
    # then PiOptimizerConfig is constructed directly from that mapping.
    saved = json.loads(json.dumps(module._config_record(original.target)))
    assert isinstance(saved["sdk_path"], str)
    monkeypatch.chdir(worker)
    replay = module.PiTargetDianaExecutor(
        tmp_path / "replay",
        envelope(),
        target=PiOptimizerConfig(**saved),
        execution_context="Fixed contract",
    )
    assert replay.target.sdk_path == caller / "runtime/sdk"
    assert replay.target.node == str(caller / "runtime/node")
    assert replay.identity == original.identity


@pytest.mark.parametrize("setting", [{"max_concurrent": 2}, {"scorer_name": "evox_problems"}])
def test_unsafe_evaluation_binding_fails_before_dispatch(tmp_path, setting):
    with pytest.raises(ValueError):
        module.PiTargetDianaExecutor(
            tmp_path, envelope(**setting), target=config(), execution_context="Fixed contract"
        )


def test_whole_evaluation_has_room_for_every_allowed_stage(tmp_path):
    with pytest.raises(ValueError, match="three target sessions"):
        module.PiTargetDianaExecutor(
            tmp_path,
            replace(envelope(), timeout_seconds=65),
            target=config(),
            execution_context="Fixed contract",
        )


def test_unbounded_outer_evaluation_retains_finite_target_and_candidate_limits(tmp_path):
    executor = module.PiTargetDianaExecutor(
        tmp_path,
        replace(envelope(), timeout_seconds=None),
        target=config(),
        execution_context="Fixed contract",
    )
    assert executor.envelope.timeout_seconds is None
    assert executor.identity["timeout_seconds"] is None
    assert executor.target.timeout_seconds == 10
    assert executor.container.timeout_seconds == 5


@pytest.mark.parametrize("context", ["", "x" * (65536 + 1), None])
def test_fixed_task_contract_is_required_and_bounded(tmp_path, context):
    with pytest.raises(ValueError, match="Execution context"):
        module.PiTargetDianaExecutor(
            tmp_path, envelope(), target=config(), execution_context=context
        )


def test_codex_binding_retains_only_auth_path_not_token(tmp_path, monkeypatch):
    auth = tmp_path / "private-auth.json"
    auth.write_text('{"tokens":{"access_token":"do-not-copy-this-token"}}')
    target = PiOptimizerConfig(
        provider="openai-codex", model="gpt-5.6-terra", codex_auth_file=auth, timeout_seconds=10
    )
    executor = module.PiTargetDianaExecutor(
        tmp_path / "evidence", envelope(), target=target, execution_context="Fixed contract"
    )
    monkeypatch.setattr(
        module, "DockerPythonRunner", lambda _: SimpleNamespace(cleanup_owner=lambda owner: None)
    )
    captured = []
    monkeypatch.setattr(
        executor, "_execute_material", lambda payload, material, **kwargs: captured.append(material)
    )
    executor.execute(DianaAgentConfigCodec().dump(artifact()), candidate_id="baseline")
    assert executor.envelope.credential_env == {}
    assert captured[0]["config"]["target"]["codex_auth_file"] == str(auth)
    assert "do-not-copy-this-token" not in json.dumps(captured) + json.dumps(executor.identity)
    assert str(auth) not in json.dumps(executor.identity)
    with pytest.raises(ValueError, match="absolute path"):
        module.PiTargetDianaExecutor(
            tmp_path / "invalid",
            envelope(),
            target=replace(target, codex_auth_file=type(auth)("auth.json")),
            execution_context="Fixed",
        )


def test_outer_worker_interruption_cleans_owned_container(tmp_path, monkeypatch):
    cleaned = []
    monkeypatch.setattr(
        module, "DockerPythonRunner", lambda _: SimpleNamespace(cleanup_owner=cleaned.append)
    )
    executor = module.PiTargetDianaExecutor(
        tmp_path, envelope(), target=config(), execution_context="Fixed contract: numpy"
    )
    payload = DianaAgentConfigCodec().dump(artifact())

    def interrupt(submitted, material, **kwargs):
        assert submitted == payload
        assert material["config"]["target"]["model"] == "fixed-model"
        assert material["config"]["target"]["isolate_process_group"] is False
        assert material["config"]["harness"] == harness()
        assert "api_key" not in material["config"]
        assert "numpy" in material["config"]["execution_context"]
        raise KeyboardInterrupt

    monkeypatch.setattr(executor, "_execute_material", interrupt)
    with pytest.raises(KeyboardInterrupt):
        executor.execute(payload, candidate_id="test")
    assert len(cleaned) == 1 and cleaned[0].startswith("hebe-eval-")
    assert DianaAgentConfigCodec().load(payload) == artifact()
    log = executor.root / "target-events" / (cleaned[0] + ".jsonl")
    reserved = json.loads(log.read_text())["event"]
    assert reserved["type"] == "target_execution_reserved"
    assert reserved["candidate_id"] == "test"
    assert reserved["artifact_sha256"] == hashlib.sha256(payload.content).hexdigest()
    assert log.stat().st_mode & 0o777 == 0o600


def agent_config(tmp_path):
    target = replace(config(), isolate_process_group=False)
    event_path = tmp_path / ("hebe-eval-" + "b" * 32 + ".jsonl")
    event_path.touch(mode=0o600)
    return {
        "harness": harness(),
        "target": module._config_record(target),
        "target_identity": PiOptimizerSession(target).identity,
        "container_owner": "hebe-eval-" + "b" * 32,
        "execution_context": "Fixed execution limits.",
        "api_key": "worker-only-key",
        "target_event_log": str(event_path),
    }


def test_target_output_and_actual_inputs_are_retained_without_private_events(tmp_path, monkeypatch):
    calls = []

    class SyntheticRunner:
        def __init__(self, session):
            self.session = session

        def run(self, problem, candidate, *, on_event):
            calls.append((problem, candidate))
            on_event({"type": "synthetic_stage", "rendered_input": problem})
            assert os.environ[module._PRIVATE_KEY_ENV] == "worker-only-key"
            return SimpleNamespace(
                answer=SOURCE,
                answer_sha256=hashlib.sha256(SOURCE.encode()).hexdigest(),
                harness_sha256=digest(candidate),
                usage={"input": 2, "output": 3},
                stages=[
                    {
                        "index": 0,
                        "system_prompt": candidate["system_prompt"],
                        "rendered_input": problem,
                        "output": "Submitted the program.",
                        "session_identity": {
                            **self.session.identity,
                            "tools": ["submit_answer"],
                            "skills": [],
                        },
                        "events": [{"private": "must-not-project"}],
                        "usage": {"input": 2, "output": 3},
                    }
                ],
            )

    monkeypatch.setattr(module, "TargetPiRunner", SyntheticRunner)
    monkeypatch.setenv(module._PRIVATE_KEY_ENV, "restore-me")
    agent = module.PiTargetAgent()
    agent.setup(agent_config(tmp_path))
    response = agent.solve(BenchmarkTask("case", "PUBLIC_TASK", None))
    assert response.answer == SOURCE
    assert calls == [("PUBLIC_TASK\n\nFixed execution limits.", harness())]
    trace = response.metadata["target_trace"]
    assert trace["generated_source"] == SOURCE
    assert trace["stages"][0]["model_identity"]["model"] == "fixed-model"
    assert "private" not in json.dumps(trace)
    assert response.metadata["target_events"][0]["events"] == [{"private": "must-not-project"}]
    assert response.token_usage == {"prompt_tokens": 2, "completion_tokens": 3}
    assert os.environ[module._PRIVATE_KEY_ENV] == "restore-me"
    with pytest.raises(ValueError, match="public text"):
        agent.solve(BenchmarkTask("case", "PUBLIC_TASK", "private-answer"))


def test_target_failure_does_not_submit_source_and_restores_api_environment(tmp_path, monkeypatch):
    def fail(*args, on_event):
        assert os.environ[module._PRIVATE_KEY_ENV] == "worker-only-key"
        on_event({"type": "synthetic_stage_started", "rendered_input": "actual failing input"})
        raise RuntimeError("synthetic model failure")

    monkeypatch.setattr(module, "TargetPiRunner", lambda session: SimpleNamespace(run=fail))
    monkeypatch.delenv(module._PRIVATE_KEY_ENV, raising=False)
    agent = module.PiTargetAgent()
    agent.setup(agent_config(tmp_path))
    with pytest.raises(RuntimeError, match="synthetic model failure"):
        agent.solve(BenchmarkTask("case", "PUBLIC_TASK", None))
    assert module._PRIVATE_KEY_ENV not in os.environ
    saved = [json.loads(line) for line in agent.event_path.read_text().splitlines()]
    assert [row["event"]["type"] for row in saved] == [
        "target_call_started",
        "synthetic_stage_started",
        "target_call_failed",
    ]
    assert saved[1]["event"]["rendered_input"] == "actual failing input"
    assert "worker-only-key" not in agent.event_path.read_text()


def target_trace():
    return {
        "schema": "alphahebe.pi-target-trace.v1",
        "artifact_sha256": digest(artifact()),
        "harness_sha256": digest(harness()),
        "answer_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(),
        "generated_source": SOURCE,
        "stages": [
            {
                "index": 0,
                "system_prompt": "Fixed protocol. " + harness()["system_prompt"],
                "rendered_input": json.dumps(
                    {
                        "problem": "PUBLIC_TASK\n\nFixed contract",
                        "stage_index": 0,
                        "stage_count": 1,
                        "stage_instructions": harness()["stages"][0],
                        "previous_stage_outputs": [],
                    }
                ),
                "output": "Actual final prose",
                "model_identity": {
                    "provider": "fixture",
                    "model": "fixed-model",
                    "thinking_level": "off",
                    "version": "1.5.0",
                    "tools": ["submit_answer"],
                    "skills": [],
                },
            }
        ],
    }


def test_training_projection_includes_generated_source_not_scorer_placeholder(tmp_path):
    run_id = "a" * 32
    result_dir = tmp_path / run_id
    result_dir.mkdir()
    trace = target_trace()
    result = {
        "runtime": {"revision": "fixed"},
        "records": [
            {
                "task_id": "public-task",
                "sample_index": 0,
                "problem": "PUBLIC_TASK",
                "predicted": "<submitted source>",
                "trajectory": [{"role": "assistant", "content": "<submitted source>"}],
                "score": 0.4,
                "correct": True,
                "ground_truth": "private-answer",
                "rationale": "private-scorer-rationale",
                "metadata": {"target_trace": trace, "private": "private-host-path"},
                "score_metadata": {
                    "source_sha256": trace["answer_sha256"],
                    "metrics": {"validity": 1.0},
                },
            }
        ],
    }
    (result_dir / "result.json").write_text(json.dumps(result))
    evidence = SimpleNamespace(
        artifact_digest=digest(artifact()),
        score=0.4,
        rewards=(0.4,),
        trajectory_refs=(f"diana://{run_id}",),
    )
    repository = SimpleNamespace(
        get_execution=lambda key: SimpleNamespace(artifact_version_id="version-1"),
        load_payload=lambda version: DianaAgentConfigCodec().dump(artifact()),
    )
    collector = SimpleNamespace(
        authority="search",
        evidence={"C0": evidence},
        repository=repository,
        execution_id_for=lambda candidate: "execution-1",
    )
    executor = SimpleNamespace(
        root=tmp_path,
        runtime=result["runtime"],
        envelope=envelope(),
        execution_context="Fixed contract",
        target_identity=PiOptimizerSession(config()).identity,
    )
    feedback = SimpleNamespace(candidate_id="C0", artifact_digest=digest(artifact()), score=0.4)
    projection = module.PiTargetTrainingFeedback(collector, executor)
    projected = projection(feedback)
    assert projected["examples"][0]["output"] == SOURCE
    assert projected["examples"][0]["target_trace"] == trace
    assert "private" not in json.dumps(projected)
    result["records"][0]["score_metadata"]["source_sha256"] = "0" * 64
    (result_dir / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Scored program differs"):
        projection(feedback)
    result["records"][0]["score_metadata"]["source_sha256"] = trace["answer_sha256"]
    result["records"][0]["metadata"]["target_trace"]["artifact_sha256"] = "0" * 64
    (result_dir / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="different harness artifact"):
        projection(feedback)
    result["records"][0]["metadata"]["target_trace"]["artifact_sha256"] = digest(artifact())
    result["records"][0]["metadata"]["target_trace"]["harness_sha256"] = "0" * 64
    (result_dir / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="retained CAS artifact"):
        projection(feedback)


def test_trace_rejects_arbitrary_fields_and_changed_source():
    original = target_trace()
    changed = copy.deepcopy(original)
    changed["generated_source"] += "# changed"
    with pytest.raises(ValueError, match="digest"):
        module._project_trace(changed)
    changed = copy.deepcopy(original)
    changed["stages"][0]["private"] = "host-path"
    with pytest.raises(ValueError, match="Unexpected target stage"):
        module._project_trace(changed)
    with pytest.raises(ValueError, match="Only search"):
        module.PiTargetTrainingFeedback(SimpleNamespace(authority="promotion"), object())

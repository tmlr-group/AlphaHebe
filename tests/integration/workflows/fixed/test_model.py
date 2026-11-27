"""Constructed YAML-to-checkpoint lifecycle fixtures; no training numerics or GPU use."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.agent.model import AgentModelOptimizer
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed.config import PipelineConfigError, load_pipeline_config
from alphahebe.workflows.fixed.tasks.model import create_model_task

_BINDINGS = """
import hashlib
import json
import shutil
from pathlib import Path
from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelTrainingResult,
    TrainingCheckpoint,
)

class Trainer:
    public_identity = {"provider": "constructed-trainer"}
    def __init__(self, output):
        self.output = Path(output)
        self.requests = []
    def train(self, request, *, job_id):
        self.requests.append(request)
        destination = self.output / job_id
        shutil.copytree(request.checkpoint.directory, destination)
        (destination / "weights").write_text("trained constructed fixture")
        checkpoint = ModelCheckpoint.capture(destination, format="constructed",
            tokenizer_files=("tokenizer",), template_files=("template",))
        receipt = self.output / (job_id + ".json")
        receipt.write_text(json.dumps({"request_digest": request.digest, "job_id": job_id}))
        return ModelTrainingResult(request.digest,
            (TrainingCheckpoint(request.total_steps, checkpoint),), str(receipt),
            hashlib.sha256(receipt.read_bytes()).hexdigest(), {"fixture": True})

class Search:
    public_identity = {"evaluator": "constructed-search"}
    model_identity = {"provider": "local", "model": "constructed-model",
        "backend": "checkpoint", "options": {}}
    task_ids = ("train",)
    def collect(self, version, candidate_id):
        return ExecutionEvidence(candidate_id, "complete", artifact_digest=version.artifact_digest,
            evaluator_digest="fixed-search", score=0 if candidate_id == "baseline" else 1)
    def feedback(self, evidence):
        return {"evidence_ids": [evidence.candidate_id + "/0"], "examples": [{"task_id": "train",
            "public_input": {"case": "public constructed input"}, "target": "fixed",
            "output": "wrong" if evidence.candidate_id == "baseline" else "fixed"}]}

class Promotion:
    public_identity = {"evaluator": "constructed-protected"}
    task_ids = ("heldout",)
    def __init__(self):
        self.calls = []
    def collect(self, version, candidate_id):
        self.calls.append(candidate_id)
        return ExecutionEvidence(candidate_id, "complete", artifact_digest=version.artifact_digest,
            evaluator_digest="fixed-promotion", score=0 if candidate_id == "incumbent" else 1)

def trainer(output): return Trainer(output)
def search(): return Search()
def promotion(): return Promotion()
"""


@pytest.fixture
def model_yaml(tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (baseline / name).write_text(name)
    (tmp_path / "bindings.py").write_text(_BINDINGS)
    sampling = {
        "round_id": "training",
        "task_ids": ["train"],
        "group_size": 2,
        "max_new_tokens": 4,
        "temperature": 1,
        "seed": 0,
    }
    training = {
        "sampling": sampling,
        "total_steps": 2,
        "learning_rate": 0.001,
        "micro_batch_size": 2,
        "max_prompt_tokens": 16,
    }
    data = {
        "schema": "alphahebe.pipeline.v1",
        "run": {"id": "model-yaml", "output": "output"},
        "models": {
            "optimizer": {
                "provider": "fixture",
                "model": "optimizer",
                "api_key_env": "FIXTURE_KEY",
            },
            "target": {"provider": "local", "model": "constructed-model", "backend": "checkpoint"},
            "initial_checkpoint": {
                "directory": "baseline",
                "format": "constructed",
                "tokenizer_files": ["tokenizer"],
                "template_files": ["template"],
            },
        },
        "task": {
            "adapter": "model",
            "objective": "Repair constructed output",
            "options": {
                "feedback_identity": {"projection": "constructed-model-test.v1"},
            },
        },
        "candidate": {
            "kind": "model",
            "options": {
                "max_training_steps": 2,
                "recipes": {
                    "sft": {
                        **training,
                        "algorithm": "sft",
                        "data_selection": {"policy": "all_valid"},
                    },
                    "grpo": {**training, "algorithm": "grpo"},
                },
            },
        },
        "execution": {
            "options": {
                "trainer": {"factory": "bindings.py:trainer", "inject": {"output": "output"}},
                "search_collector": {"factory": "bindings.py:search"},
            }
        },
        "search": {
            "method": "model",
            "iterations": 1,
            "max_trials": 2,
            "revision": {"strategy": "repair-until-pass", "max_revisions": 0},
        },
        "acceptance": {
            "promotion": "independent",
            "options": {
                "promotion": {"factory": "bindings.py:promotion"},
            },
        },
    }
    return tmp_path, data


def compose(model_yaml):
    directory, data = model_yaml
    source = directory / "pipeline.yaml"
    source.write_text(yaml.safe_dump(data))
    config = load_pipeline_config(source)
    output = Path(config.run["output"])
    output.mkdir(exist_ok=True)
    repository = RunRepository(output / "history")
    task = create_model_task(config, {"output": output, "repository": repository})
    return config, task, repository


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_yaml_drives_diagnosed_training_and_independent_promotion(model_yaml, algorithm):
    config, task, repository = compose(model_yaml)

    class Session:
        identity = {"runtime": "constructed-session"}

        def run(self, prompt, *, tools, **kwargs):
            handlers = {tool.name: tool.handler for tool in tools}
            assert task.controller.promotion.calls == []
            handlers["evaluate_candidate"]({"candidate_id": "baseline"})
            evidence = handlers["read_evidence"]({"candidate_id": "baseline"})
            diagnosis = handlers["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": evidence["evidence_ids"],
                    "finding": "Wrong constructed output",
                    "hypothesis": "Weight update repairs output",
                    "proposed_change": "Train an authorized recipe",
                    "validation_plan": "Measure output",
                }
            )["diagnosis_id"]
            handlers["record_repair_checks"](
                {
                    "diagnosis_id": diagnosis,
                    "checks": [
                        {
                            "evidence_id": evidence["evidence_ids"][0],
                            "kind": "repair",
                            "path": ["output"],
                            "expected": "fixed",
                        }
                    ],
                }
            )
            candidate = handlers["train_model"](
                {"parent_id": "baseline", "diagnosis_id": diagnosis, "recipe_id": algorithm}
            )["candidate_id"]
            assert (
                handlers["evaluate_candidate"]({"candidate_id": candidate})["status"] == "eligible"
            )
            handlers["finish"]({"candidate_id": candidate, "reason": "Constructed repair passed"})
            assert task.controller.promotion.calls == []
            return OptimizerSessionResult("finished", {}, (), self.identity)

    optimizer = AgentModelOptimizer(
        session=Session(),
        objective=config.task["objective"],
        max_tool_calls=config.search["max_tool_calls"],
    )
    result = task.controller.optimize(
        config.run["id"],
        task.checkpoint,
        optimizer=optimizer,
        recipes=task.recipes,
        search=task.search,
        feedback=task.feedback,
        feedback_identity=task.feedback_identity,
        budget=task.budget,
        max_repair_attempts=config.search["revision"]["max_revisions"],
    )
    assert result.decision.outcome == "promoted"
    assert task.controller.trainer.requests[0].algorithm == algorithm
    assert task.recipes[algorithm].sampling.policy == task.checkpoint.policy
    assert task.controller.promotion.calls == ["incumbent", "candidate"]
    assert repository.get_run(config.run["id"]).run_id == config.run["id"]
    assert len(result.training_execution_ids) == 1


def test_checkpoint_publication_layout_is_checked_before_factories(model_yaml, monkeypatch):
    directory, data = model_yaml
    checkpoint = ModelCheckpoint.capture(
        directory / "baseline",
        format="constructed",
        tokenizer_files=("tokenizer",),
        template_files=("template",),
    )
    (directory / "manifest.json").write_text(json.dumps(asdict(checkpoint)))
    data["models"]["initial_checkpoint"] = {"manifest": "manifest.json"}

    def forbid_verification(*args, **kwargs):
        pytest.fail("workflow admission must not rehash published weights")

    monkeypatch.setattr(ModelCheckpoint, "verify", forbid_verification)
    _, task, _ = compose(model_yaml)
    assert task.checkpoint == checkpoint
    (directory / "baseline/weights").write_text("tampered")
    with pytest.raises(ValueError, match="layout differs"):
        compose(model_yaml)


@pytest.mark.parametrize(
    "block,key,value,match",
    [
        ("run", "resume", True, "resume"),
        ("acceptance", "promotion", "disabled", "independent"),
        ("search", "session_retry_limit", 1, "retry"),
        ("search", "controller_session_rollover", True, "rollover"),
        (
            "search",
            "revision",
            {"strategy": "sequential-repair", "max_revisions": 1},
            "conditional",
        ),
        ("search", "scoring", {"quality_direction": "minimize"}, "composite scoring"),
        ("search", "batches", {"reflection_size": 2}, "sampling"),
    ],
)
def test_model_capability_gaps_rejected_before_execution(model_yaml, block, key, value, match):
    _, data = model_yaml
    data[block][key] = value
    with pytest.raises(ValueError, match=match):
        compose(model_yaml)


@pytest.mark.parametrize("key,value", [("repeats", 1), ("workers", 1), ("timeout_seconds", 600)])
def test_workflow_execution_settings_are_not_accepted_for_model(model_yaml, key, value):
    _, data = model_yaml
    data["execution"][key] = value
    with pytest.raises(PipelineConfigError, match="Unknown execution"):
        compose(model_yaml)


def test_model_binding_mismatch_and_recipe_policy_override_rejected(model_yaml):
    _, data = model_yaml
    data["models"]["target"]["model"] = "unhonored-model"
    with pytest.raises(ValueError, match="honor models.target.model"):
        compose(model_yaml)
    data["models"]["target"]["model"] = "constructed-model"
    data["candidate"]["options"]["recipes"]["sft"]["sampling"]["policy"] = {}
    with pytest.raises(ValueError, match="Unknown.*sampling.*policy"):
        compose(model_yaml)


def test_recipe_budget_and_missing_feedback_identity_rejected(model_yaml):
    _, data = model_yaml
    data["candidate"]["options"]["max_training_steps"] = 1
    with pytest.raises(ValueError, match="entire.*budget"):
        compose(model_yaml)
    data["candidate"]["options"]["max_training_steps"] = 2
    del data["task"]["options"]["feedback_identity"]
    with pytest.raises(ValueError, match="feedback_identity"):
        compose(model_yaml)


def test_model_sampling_seed_inherits_run_or_overrides_per_recipe(model_yaml):
    _, data = model_yaml
    data["run"]["seed"] = 19
    sampling = data["candidate"]["options"]["recipes"]["sft"]["sampling"]
    data["candidate"]["options"]["recipes"]["sft"]["sampling"] = {
        key: value for key, value in sampling.items() if key != "seed"
    }
    _, task, _ = compose(model_yaml)
    assert task.recipes["sft"].sampling.seed == 19
    assert task.recipes["grpo"].sampling.seed == 0


def test_real_backend_template_parses_without_importing_or_loading_checkpoint():
    path = Path(__file__).parents[4] / "tests/fixtures/legacy_examples/workflows/fixed/model.yaml"
    config = load_pipeline_config(path)
    assert config.candidate["kind"] == "model"
    assert config.execution == {"options": config.execution["options"]}
    assert config.search["kind"] == "model"


def _drive_tools(tools, algorithm):
    handlers = {tool.name: tool.handler for tool in tools}
    handlers["evaluate_candidate"]({"candidate_id": "baseline"})
    evidence = handlers["read_evidence"]({"candidate_id": "baseline"})
    diagnosis = handlers["record_diagnosis"](
        {
            "candidate_id": "baseline",
            "evidence_ids": evidence["evidence_ids"],
            "finding": "Wrong constructed output",
            "hypothesis": "Weight update repairs output",
            "proposed_change": "Train an authorized recipe",
            "validation_plan": "Measure output",
        }
    )["diagnosis_id"]
    handlers["record_repair_checks"](
        {
            "diagnosis_id": diagnosis,
            "checks": [
                {
                    "evidence_id": evidence["evidence_ids"][0],
                    "kind": "repair",
                    "path": ["output"],
                    "expected": "fixed",
                }
            ],
        }
    )
    candidate = handlers["train_model"](
        {"parent_id": "baseline", "diagnosis_id": diagnosis, "recipe_id": algorithm}
    )["candidate_id"]
    assert handlers["evaluate_candidate"]({"candidate_id": candidate})["status"] == "eligible"
    handlers["finish"]({"candidate_id": candidate, "reason": "Constructed repair passed"})


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_run_pipeline_runs_model_recipe_with_durable_configuration(model_yaml, algorithm):
    from alphahebe.workflows.fixed.runtime import run_pipeline

    directory, data = model_yaml
    source = directory / "pipeline.yaml"
    source.write_text(yaml.safe_dump(data))

    class Session:
        identity = {"runtime": "constructed-session"}

        def run(self, prompt, *, tools, **kwargs):
            _drive_tools(tools, algorithm)
            return OptimizerSessionResult("finished", {}, (), self.identity)

    result = run_pipeline(source, session=Session())
    assert result["candidate_kind"] == "model"
    assert result["acceptance"]["outcome"] == "promoted"
    output = directory / "output"
    assert json.loads((output / "result.json").read_text()) == result
    token = (output / "private/history-access").read_text()
    repository = RunRepository(output / "history", protected_access_token=token)
    recorded = dict(repository.get_run(data["run"]["id"]).manifest)
    assert len(recorded["optimizer"]["run_identity_digest"]) == 64
    assert "run_identity" not in recorded["optimizer"]
    assert (
        json.loads((output / "private/configuration.json").read_text())["configuration"]["task"][
            "adapter"
        ]
        == "model"
    )


@pytest.mark.parametrize(
    "change,match",
    [
        ({"scoring": {"quality_direction": "minimize"}}, "composite scoring"),
        ({"batches": {"reflection_size": 2}}, "sampling"),
        ({"session_retry_limit": 1}, "retry"),
        ({"controller_session_rollover": True}, "rollover"),
        ({"revision": {"strategy": "sequential-repair", "max_revisions": 1}}, "conditional"),
    ],
)
def test_factory_model_task_cannot_bypass_generic_capability_validation(model_yaml, change, match):
    from alphahebe.workflows.fixed.runtime import compose_task

    directory, data = model_yaml
    data["task"]["adapter"] = "factory"
    data["task"]["options"] = {"factory": {"factory": "unimportable_binding:make_task"}}
    data["search"].update(change)
    source = directory / "factory.yaml"
    source.write_text(yaml.safe_dump(data))
    config = load_pipeline_config(source)
    with pytest.raises(ValueError, match=match):
        compose_task(config, {})  # No factory import or dispatch occurs.


def test_factory_model_task_requires_independent_promotion(model_yaml):
    from alphahebe.workflows.fixed.runtime import compose_task

    directory, data = model_yaml
    data["task"]["adapter"] = "factory"
    data["task"]["options"] = {"factory": {"factory": "unimportable_binding:make_task"}}
    data["acceptance"]["promotion"] = "disabled"
    source = directory / "factory.yaml"
    source.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="independent"):
        compose_task(load_pipeline_config(source), {})


def test_optimizer_owner_binding_never_exposes_private_configuration():
    class Session:
        identity = {"runtime": "constructed-session"}

    private = {"protected": {"task_ids": ["private-heldout-task"], "path": "/private/evaluation"}}
    optimizer = AgentModelOptimizer(
        session=Session(), objective="Repair model", run_identity=private
    )
    identity = optimizer.identity
    assert len(identity["run_identity_digest"]) == 64
    assert "private-heldout-task" not in json.dumps(identity)
    assert "/private/evaluation" not in json.dumps(identity)
    private["protected"]["task_ids"].append("mutated")
    assert optimizer.identity == identity


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_real_pi_sdk_runs_yaml_model_pipeline(model_yaml, algorithm, monkeypatch):
    """Actual pinned Node/SDK transport with localhost fixture responses and fake weights."""
    import os
    import shutil
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from alphahebe.workflows.fixed.runtime import run_pipeline

    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    sdk = Path(os.environ.get("ALPHAHEBE_TEST_PI_SDK", "missing-pi-sdk"))
    if not node or not (sdk / "package.json").is_file():
        pytest.skip("Set ALPHAHEBE_TEST_NODE/ALPHAHEBE_TEST_PI_SDK for pinned SDK transport")
    requests = []

    def results(request):
        names, values = {}, {}
        for message in request["messages"]:
            for call in message.get("tool_calls", []):
                names[call["id"]] = call["function"]["name"]
            if message.get("role") == "tool":
                values[names[message["tool_call_id"]]] = json.loads(message["content"])
        return values

    def next_tool(request, index):
        observed = results(request)
        if index == 0:
            return "evaluate_candidate", {"candidate_id": "baseline"}
        if index == 1:
            return "read_evidence", {"candidate_id": "baseline"}
        if index == 2:
            return "record_diagnosis", {
                "candidate_id": "baseline",
                "evidence_ids": observed["read_evidence"]["evidence_ids"],
                "finding": "Wrong constructed output",
                "hypothesis": "Training repairs output",
                "proposed_change": "Update weights",
                "validation_plan": "Measure actual output",
            }
        if index == 3:
            return "record_repair_checks", {
                "diagnosis_id": observed["record_diagnosis"]["diagnosis_id"],
                "checks": [
                    {
                        "evidence_id": observed["read_evidence"]["evidence_ids"][0],
                        "kind": "repair",
                        "path": ["output"],
                        "expected": "fixed",
                    }
                ],
            }
        if index == 4:
            return "train_model", {
                "parent_id": "baseline",
                "diagnosis_id": observed["record_diagnosis"]["diagnosis_id"],
                "recipe_id": algorithm,
            }
        if index == 5:
            return "evaluate_candidate", {"candidate_id": observed["train_model"]["candidate_id"]}
        if index == 6:
            return "finish", {
                "candidate_id": observed["train_model"]["candidate_id"],
                "reason": "Actual output check passed",
            }
        return None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            index = len(requests) - 1
            step = next_tool(request, index)
            if step is None:
                delta, reason = {"content": "Constructed model repair complete."}, "stop"
            else:
                name, arguments = step
                delta, reason = (
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"call-{index}",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ]
                    },
                    "tool_calls",
                )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": f"response-{index}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "fixture",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
            chunk["usage"] = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("HEBE_PIPELINE_TEST_KEY", "synthetic-localhost-key")
    directory, data = model_yaml
    data["models"]["optimizer"] = {
        "provider": "synthetic-pipeline",
        "model": "fixture",
        "node": node,
        "sdk_path": str(sdk),
        "base_url": f"http://127.0.0.1:{server.server_port}/v1",
        "api_key_env": "HEBE_PIPELINE_TEST_KEY",
        "timeout_seconds": 30,
        "request_timeout_seconds": 10,
        "context_window": 32768,
        "max_tokens": 2048,
    }
    source = directory / "real-pi.yaml"
    source.write_text(yaml.safe_dump(data))
    try:
        result = run_pipeline(source)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert result["acceptance"]["outcome"] == "promoted"
    assert len(result["training_execution_ids"]) == 1
    assert len(requests) == 8
    assert requests[-1]["model"] == "fixture"
    observed = results(requests[-1])
    assert observed["finish"]["selected"] == observed["train_model"]["candidate_id"]

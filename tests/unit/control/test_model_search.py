"""Constructed full model-agent pipeline; no numerical training or paid calls."""

import copy
import hashlib
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import pytest

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.evidence import ExecutionEvidence
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelSearchBudget,
    ModelTrainingRequest,
    ModelTrainingResult,
    TrainingCheckpoint,
    TrainingCost,
)
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.optimization.methods.agent.model import AgentModelOptimizer
from alphahebe.optimization.methods.model.sft.selection import SFTSelection
from alphahebe.runs import RunRepository


@pytest.fixture
def pipeline(tmp_path):
    root = tmp_path / "baseline"
    root.mkdir()
    for name in ("weights", "tokenizer", "template"):
        (root / name).write_text(name)
    checkpoint = ModelCheckpoint.capture(
        root, format="constructed", tokenizer_files=("tokenizer",), template_files=("template",)
    )
    request = ModelTrainingRequest(
        "sft",
        checkpoint,
        SamplingPlan("training", checkpoint.policy, ("train",), 2, 4, 1, 7),
        2,
        0.001,
        2,
        16,
        SFTSelection("all_valid"),
    )
    repo = RunRepository(tmp_path / "history")

    class Trainer:
        public_identity = {"provider": "constructed-native-trainer", "gpu": "caller-bound"}

        def __init__(self):
            self.requests = []
            self.failure = None
            self.no_change = False
            self.change_template = False

        def train(self, request, *, job_id):
            self.requests.append(request)
            if self.failure:
                raise self.failure
            folder = tmp_path / job_id
            shutil.copytree(request.checkpoint.directory, folder)
            if not self.no_change:
                (folder / "weights").write_text(f"fixture-update-{len(self.requests)}")
            if self.change_template:
                (folder / "template").write_text("unauthorized changed template")
            model = ModelCheckpoint.capture(
                folder,
                format="constructed",
                tokenizer_files=("tokenizer",),
                template_files=("template",),
            )
            receipt = tmp_path / f"{job_id}.json"
            receipt.write_text(json.dumps({"request": request.digest, "job_id": job_id}))
            return ModelTrainingResult(
                request.digest,
                (TrainingCheckpoint(request.total_steps, model),),
                str(receipt),
                hashlib.sha256(receipt.read_bytes()).hexdigest(),
                {"fixture": True},
                cost=TrainingCost(model_calls=2, wall_seconds=0.1),
            )

    class Search:
        public_identity = {"evaluator": "constructed-authorized-training", "harness_digest": None}
        task_ids = ("train",)

        def __init__(self):
            self.calls = []
            self.outputs = ["wrong", "wrong", "fixed"]
            self.rows = {}
            self.malformed = False
            self.failed = False

        def collect(self, version, candidate_id):
            self.calls.append(candidate_id)
            index = len(self.calls) - 1
            self.rows[candidate_id] = {
                "evidence_ids": [f"{candidate_id}/0"],
                "examples": [
                    {
                        "task_id": "train",
                        "public_input": {"case": "public"},
                        "target": "fixed",
                        "output": self.outputs[index],
                    }
                ],
            }
            return ExecutionEvidence(
                candidate_id,
                "failed" if self.failed else "complete",
                artifact_digest=version.artifact_digest,
                evaluator_digest="fixed-search",
                score=None if self.failed else float(index),
                error="constructed failure" if self.failed else None,
            )

        def feedback(self, evidence):
            if self.malformed:
                return {"examples": [], "evidence_ids": []}
            return copy.deepcopy(self.rows[evidence.candidate_id])

    class Promotion:
        public_identity = {"evaluator": "constructed-protected"}
        task_ids = ("secret-heldout",)

        def __init__(self):
            self.calls = []
            self.candidate_score = 1.0

        def collect(self, version, candidate_id):
            self.calls.append(candidate_id)
            return ExecutionEvidence(
                candidate_id,
                "complete",
                artifact_digest=version.artifact_digest,
                evaluator_digest="fixed-protected",
                score=(0 if candidate_id == "incumbent" else self.candidate_score),
            )

    trainer, search, promotion = Trainer(), Search(), Promotion()
    controller = ModelOptimizationController(repo, trainer, promotion)

    def run(script=None, *, budget=None, repairs=1, recipes=None, calls=64, session=None):
        class Session:
            identity = {"runtime": "constructed-session"}

            def run(self, prompt, *, tools, skills, **kwargs):
                assert [skill.name for skill in skills] == ["model-training", "diagnose"]
                assert promotion.calls == []
                script({tool.name: tool.handler for tool in tools})
                assert promotion.calls == []  # No protected result enters the live agent.
                return OptimizerSessionResult("finished", {"total_tokens": 12}, (), self.identity)

        optimizer = AgentModelOptimizer(
            session=session or Session(), objective="Repair model output", max_tool_calls=calls
        )
        return controller.optimize(
            "run",
            checkpoint,
            optimizer=optimizer,
            recipes=recipes
            or {"sft": request, "grpo": replace(request, algorithm="grpo", data_selection=None)},
            search=search,
            feedback=search.feedback,
            feedback_identity={"projection": "fixture-v1"},
            budget=budget or ModelSearchBudget(2, 4, 3),
            max_repair_attempts=repairs,
        )

    return SimpleNamespace(**locals())


def diagnose(tools):
    tools["evaluate_candidate"]({"candidate_id": "baseline"})
    evidence = tools["read_evidence"]({"candidate_id": "baseline"})
    diagnosis = tools["record_diagnosis"](
        {
            "candidate_id": "baseline",
            "evidence_ids": evidence["evidence_ids"],
            "finding": "Wrong output",
            "hypothesis": "A bounded weight update can repair it",
            "proposed_change": "Train on authorized tasks",
            "validation_plan": "Check actual output",
        }
    )["diagnosis_id"]
    tools["record_repair_checks"](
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
    return diagnosis


def train(tools, diagnosis, recipe="sft"):
    return tools["train_model"](
        {"parent_id": "baseline", "diagnosis_id": diagnosis, "recipe_id": recipe}
    )["candidate_id"]


@pytest.mark.parametrize("algorithm", ["sft", "grpo"])
def test_full_diagnose_train_failed_acceptance_revise_and_protect_promotion(pipeline, algorithm):
    p = pipeline

    def script(tools):
        state = tools["read_state"]({})
        assert "secret-heldout" not in json.dumps(state)
        assert p.checkpoint.directory not in json.dumps(state)
        assert set(state["recipes"]) == {"sft", "grpo"}
        diagnosis = diagnose(tools)
        first = train(tools, diagnosis, algorithm)
        assessed = tools["evaluate_candidate"]({"candidate_id": first})
        assert assessed["score"] == 1  # Higher score cannot excuse an unmet repair.
        assert assessed["status"] == "repair_required"
        second = tools["revise_model"]({"candidate_id": first, "recipe_id": algorithm})[
            "candidate_id"
        ]
        checked = tools["evaluate_candidate"]({"candidate_id": second})
        assert checked["status"] == "eligible"
        assert checked["repair_acceptance"]["checks"][0]["before"] == "wrong"
        assert checked["repair_acceptance"]["checks"][0]["expected"] == "fixed"
        tools["finish"]({"candidate_id": second, "reason": "Observed repair passed"})

    result = p.run(script)
    assert result.decision.outcome == "promoted"
    assert len(result.training_execution_ids) == 2
    assert result.incumbent_score == 0.0
    assert result.candidate_score == 1.0
    assert len(result.candidate_versions) == 2
    first, second = result.candidate_versions
    assert second.parent_version_id == first.version_id
    assert result.selected_version == second
    assert p.trainer.requests[1].checkpoint.policy != p.checkpoint.policy
    assert p.trainer.requests[1].sampling.policy == p.trainer.requests[1].checkpoint.policy
    assert all(r.algorithm == algorithm for r in p.trainer.requests)
    assert p.promotion.calls == ["incumbent", "candidate"]
    assert p.search.calls == ["baseline", "model-0001", "model-0002"]
    executions = p.repo.list_executions("run")
    assert len(executions) == 7 and all(e.status == "complete" for e in executions)
    training = [e for e in executions if e.envelope["authority"] == "training"]
    assert all(e.cost["model_calls"] == 2 for e in training)
    reopened = RunRepository(p.tmp_path / "history")
    assert reopened.get_promotion(result.decision.decision_id) == result.decision
    with pytest.raises(RuntimeError, match="already exists"):
        p.run(script)
    assert len(p.trainer.requests) == 2


@pytest.mark.parametrize("score,outcome", [(0, "retained"), (-1, "retained"), (1, "promoted")])
def test_passing_repair_still_needs_independent_promotion(pipeline, score, outcome):
    p = pipeline
    p.search.outputs[1] = "fixed"
    p.promotion.candidate_score = score

    def script(tools):
        candidate = train(tools, diagnose(tools))
        assert tools["evaluate_candidate"]({"candidate_id": candidate})["status"] == "eligible"
        tools["finish"]({"candidate_id": candidate, "reason": "Search check passed"})

    assert p.run(script).decision.outcome == outcome


@pytest.mark.parametrize("action", ["select", "weaken", "rediagnose"])
def test_failed_repair_cannot_be_selected_or_weakened(pipeline, action):
    def script(tools):
        diagnosis = diagnose(tools)
        candidate = train(tools, diagnosis)
        tools["evaluate_candidate"]({"candidate_id": candidate})
        if action == "select":
            tools["finish"]({"candidate_id": candidate, "reason": "Higher score"})
        elif action == "weaken":
            tools["record_repair_checks"]({"diagnosis_id": diagnosis, "checks": []})
        else:
            tools["record_diagnosis"](
                {
                    "candidate_id": candidate,
                    "evidence_ids": [candidate + "/0"],
                    "finding": "Ignore original check",
                    "hypothesis": "Weaken",
                    "proposed_change": "No",
                    "validation_plan": "No",
                }
            )

    with pytest.raises(ValueError):
        pipeline.run(script)
    assert pipeline.promotion.calls == []
    assert not pipeline.repo.list_promotions("run")


def test_exhausted_repairs_can_conservatively_retain_baseline(pipeline):
    def script(tools):
        candidate = train(tools, diagnose(tools))
        assert tools["evaluate_candidate"]({"candidate_id": candidate})["status"] == "rejected"
        tools["finish"]({"candidate_id": "baseline", "reason": "No accepted repair"})

    result = pipeline.run(script, repairs=0)
    assert result.selected_version == result.baseline_version
    assert result.decision.reason == "no_change"


@pytest.mark.parametrize("budget", [ModelSearchBudget(1, 4, 3), ModelSearchBudget(2, 3, 3)])
def test_cumulative_job_and_step_budget_refuses_revision_before_dispatch(pipeline, budget):
    def script(tools):
        candidate = train(tools, diagnose(tools))
        tools["evaluate_candidate"]({"candidate_id": candidate})
        tools["revise_model"]({"candidate_id": candidate, "recipe_id": "sft"})

    with pytest.raises(ValueError, match="budget exhausted"):
        pipeline.run(script, budget=budget)
    assert len(pipeline.trainer.requests) == 1
    assert pipeline.promotion.calls == []


def test_evaluation_budget_refuses_dispatch_and_never_fabricates_zero(pipeline):
    def script(tools):
        candidate = train(tools, diagnose(tools))
        tools["evaluate_candidate"]({"candidate_id": candidate})

    with pytest.raises(ValueError, match="evaluation budget"):
        pipeline.run(script, budget=ModelSearchBudget(1, 2, 1))
    assert pipeline.search.calls == ["baseline"]
    assert pipeline.promotion.calls == []


@pytest.mark.parametrize("kind", ["recipe", "scope", "missing-checks"])
def test_unauthorized_training_requests_never_dispatch(pipeline, kind):
    def script(tools):
        diagnosis = diagnose(tools)
        args = {"parent_id": "baseline", "diagnosis_id": diagnosis, "recipe_id": "sft"}
        if kind == "recipe":
            args["recipe_id"] = "unknown"
        elif kind == "scope":
            args["gpu"] = "7"
        else:
            tools["record_repair_checks"]({"diagnosis_id": diagnosis, "checks": []})
        tools["train_model"](args)

    with pytest.raises(ValueError):
        pipeline.run(script)
    assert pipeline.trainer.requests == []


@pytest.mark.parametrize("failure", [TimeoutError("unknown dispatch"), KeyboardInterrupt()])
def test_training_failure_or_cancellation_cannot_be_hidden_by_agent(pipeline, failure):
    p = pipeline
    p.trainer.failure = failure

    def script(tools):
        diagnosis = diagnose(tools)
        with pytest.raises(type(failure)):
            train(tools, diagnosis)
        # Even a runtime that swallows tool exceptions cannot get a promotion.

    with pytest.raises(RuntimeError, match="did not finish"):
        p.run(script)
    assert p.promotion.calls == []
    execution = [e for e in p.repo.list_executions("run") if e.envelope["authority"] == "training"][
        0
    ]
    assert execution.status == ("failed" if isinstance(failure, Exception) else "cancelled")
    with pytest.raises(RuntimeError, match="already exists"):
        p.run(script)
    assert len(p.trainer.requests) == 1


@pytest.mark.parametrize("overlap", ["search", "training"])
def test_protected_task_overlap_fails_before_session_or_training(pipeline, overlap):
    p = pipeline
    if overlap == "search":
        p.search.task_ids = p.promotion.task_ids
        recipes = None
    else:
        recipes = {
            "sft": replace(
                p.request, sampling=replace(p.request.sampling, task_ids=p.promotion.task_ids)
            )
        }
    with pytest.raises(ValueError, match="disjoint"):
        p.run(lambda tools: pytest.fail("Session must not start"), recipes=recipes)
    assert p.trainer.requests == [] and p.promotion.calls == []


@pytest.mark.parametrize("failure", ["malformed", "failed"])
def test_incomplete_observations_cannot_enable_training(pipeline, failure):
    setattr(pipeline.search, failure, True)
    with pytest.raises((ValueError, RuntimeError)):
        pipeline.run(diagnose)
    assert pipeline.trainer.requests == []


def test_bound_runtime_drift_stops_before_training(pipeline):
    def script(tools):
        diagnosis = diagnose(tools)
        pipeline.trainer.public_identity = {"provider": "changed"}
        train(tools, diagnosis)

    with pytest.raises(ValueError, match="identity changed"):
        pipeline.run(script)
    assert pipeline.trainer.requests == []


def test_tool_budget_does_not_allow_hidden_extra_dispatch(pipeline):
    with pytest.raises(RuntimeError, match="tool budget"):
        pipeline.run(diagnose, calls=1)
    assert pipeline.search.calls == ["baseline"]
    assert pipeline.trainer.requests == []


def test_real_pi_sdk_drives_diagnosed_sft_and_grpo_pipeline(pipeline, monkeypatch):
    """Actual SDK/tool/schema transport; constructed trainers and local HTTP model."""
    import os
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from pathlib import Path

    from alphahebe.integrations.pi import PiOptimizerConfig, PiOptimizerSession

    node = shutil.which(os.environ.get("ALPHAHEBE_TEST_NODE") or "node")
    sdk = Path(
        os.environ.get(
            "ALPHAHEBE_TEST_PI_SDK",
            Path(__file__).parents[3]
            / "alphahebe/integrations/pi/node_modules/@earendil-works/pi-coding-agent",
        )
    )
    if not node or not (sdk / "package.json").is_file():
        pytest.skip("Install pinned Pi SDK and set ALPHAHEBE_TEST_NODE for actual tool transport")
    steps = [
        ("read_state", {}),
        ("evaluate_candidate", {"candidate_id": "baseline"}),
        ("read_evidence", {"candidate_id": "baseline"}),
        (
            "record_diagnosis",
            {
                "candidate_id": "baseline",
                "evidence_ids": ["baseline/0"],
                "finding": "Wrong output",
                "hypothesis": "Train model",
                "proposed_change": "Weights",
                "validation_plan": "Verify repaired output",
            },
        ),
        (
            "record_repair_checks",
            {
                "diagnosis_id": "diagnosis-0001",
                "checks": [
                    {
                        "evidence_id": "baseline/0",
                        "kind": "repair",
                        "path": ["output"],
                        "expected": "fixed",
                    }
                ],
            },
        ),
        (
            "train_model",
            {"parent_id": "baseline", "diagnosis_id": "diagnosis-0001", "recipe_id": "sft"},
        ),
        ("evaluate_candidate", {"candidate_id": "model-0001"}),
        ("revise_model", {"candidate_id": "model-0001", "recipe_id": "grpo"}),
        ("evaluate_candidate", {"candidate_id": "model-0002"}),
        ("finish", {"candidate_id": "model-0002", "reason": "Actual output check passed"}),
    ]
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            index = len(requests) - 1
            if index < len(steps):
                name, arguments = steps[index]
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": f"tool-{index}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ]
                }
                reason = "tool_calls"
            else:
                delta, reason = {"content": "Model repair completed."}, "stop"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunk = {
                "id": f"response-{index}",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "constructed",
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
    monkeypatch.setenv("HEBE_TEST_MODEL_KEY", "synthetic-key")
    session = PiOptimizerSession(
        PiOptimizerConfig(
            provider="synthetic-model-pipeline",
            model="constructed",
            node=node,
            sdk_path=sdk,
            api_key_env="HEBE_TEST_MODEL_KEY",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            timeout_seconds=45,
        )
    )
    try:
        result = pipeline.run(session=session)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert result.decision.outcome == "promoted"
    assert [r.algorithm for r in pipeline.trainer.requests] == ["sft", "grpo"]
    assert len(requests) == len(steps) + 1
    assert "secret-heldout" not in json.dumps(requests)
    assert "synthetic-key" not in json.dumps(requests)
    tools = {tool["function"]["name"] for tool in requests[0]["tools"]}
    assert tools == {name for name, _ in steps}
    assert "model-training" in json.dumps(requests[0])


@pytest.mark.parametrize("changed", ["output", "input"])
def test_regression_or_noncomparable_input_cannot_pass_acceptance(pipeline, changed):
    p = pipeline
    original = p.search.feedback
    p.search.outputs[1] = "fixed"

    def feedback(evidence):
        projected = original(evidence)
        row = projected["examples"][0]
        row["keep"] = "stable"
        if evidence.candidate_id != "baseline":
            if changed == "output":
                row["keep"] = "regressed"
            else:
                row["public_input"] = {"case": "different"}
        return projected

    p.search.feedback = feedback

    def script(tools):
        diagnosis = diagnose(tools)
        tools["record_repair_checks"](
            {
                "diagnosis_id": diagnosis,
                "checks": [
                    {
                        "evidence_id": "baseline/0",
                        "kind": "repair",
                        "path": ["output"],
                        "expected": "fixed",
                    },
                    {
                        "evidence_id": "baseline/0",
                        "kind": "preserve",
                        "path": ["keep"],
                        "expected": "stable",
                    },
                ],
            }
        )
        candidate = train(tools, diagnosis)
        result = tools["evaluate_candidate"]({"candidate_id": candidate})
        assert result["status"] == "repair_required"
        assert result["repair_acceptance"]["status"] == (
            "regressed" if changed == "output" else "unverified"
        )
        tools["finish"]({"candidate_id": "baseline", "reason": "Repair invalid"})

    result = p.run(script)
    assert result.selected_version == result.baseline_version


def test_relocated_identical_policy_cannot_win_by_sampling_noise(pipeline):
    pipeline.trainer.no_change = True
    pipeline.search.outputs[1] = "fixed"

    def script(tools):
        candidate = train(tools, diagnose(tools))
        tools["evaluate_candidate"]({"candidate_id": candidate})
        tools["finish"]({"candidate_id": candidate, "reason": "Output check passed"})

    result = pipeline.run(script)
    assert result.candidate_versions[-1].artifact_digest != result.baseline_version.artifact_digest
    assert result.selected_version == result.baseline_version
    assert result.decision.reason == "no_change"


def test_training_cannot_replace_fixed_tokenizer_or_template(pipeline):
    pipeline.trainer.change_template = True
    with pytest.raises(ValueError, match="fixed format/tokenizer/template"):
        pipeline.run(lambda tools: train(tools, diagnose(tools)))
    assert pipeline.promotion.calls == []


def test_incompatible_recipe_is_refused_before_optimizer_session(pipeline):
    def validate(request):
        if request.algorithm == "grpo":
            raise ValueError("backend does not support this recipe")

    pipeline.trainer.validate_request = validate
    with pytest.raises(ValueError, match="does not support"):
        pipeline.run(lambda tools: pytest.fail("Optimizer must not start"))
    assert pipeline.trainer.requests == [] and pipeline.search.calls == []


def test_unchanged_policy_does_not_hide_evaluator_mismatch(pipeline):
    p = pipeline
    p.trainer.no_change = True
    p.search.outputs[1] = "fixed"
    original = p.promotion.collect

    def collect(version, candidate_id):
        evidence = original(version, candidate_id)
        return replace(
            evidence,
            evaluator_digest=(
                "changed" if candidate_id == "candidate" else evidence.evaluator_digest
            ),
        )

    p.promotion.collect = collect

    def script(tools):
        candidate = train(tools, diagnose(tools))
        tools["evaluate_candidate"]({"candidate_id": candidate})
        tools["finish"]({"candidate_id": candidate, "reason": "Search passed"})

    assert p.run(script).decision.reason == "evaluator_mismatch"

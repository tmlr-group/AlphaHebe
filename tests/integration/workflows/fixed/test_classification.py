"""Synthetic bindings exercise real classification measurements and source changes."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from alphahebe.integrations.bindings.classification_search import LabeledExample
from alphahebe.optimization.lifecycle.contracts import RevisionSearchConfig, TrialBudget
from alphahebe.optimization.lifecycle.contracts.batches import SearchBatch
from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.optimization.methods.agent.legacy import GEPASearchConfig
from alphahebe.optimization.methods.agent.workflow import AgentWorkflowOptimizer
from alphahebe.workflows.fixed.config import load_pipeline_config, parse_pipeline_config
from alphahebe.workflows.fixed.task import resolve_callable
from alphahebe.workflows.fixed.tasks.classification import create_classification_task

EXAMPLES = Path(__file__).parents[4] / "tests/fixtures/legacy_examples/workflows/fixed"
CALLS = []
DATA_READS = []
VALIDATION_READS = []
RUNTIME_VERSION = 1


def demo(name):
    return resolve_callable(str(EXAMPLES / "classification_demo.py") + ":" + name)


def source_setup():
    scope, incumbent, original = demo("setup")()
    # The old consumer setup returns seven items; configured indexes select roles.
    return None, original, None, scope, incumbent, None, None


def dataset():
    DATA_READS.append("train")
    return [
        LabeledExample(**json.loads(line))
        for line in (EXAMPLES / "classification_data.jsonl").read_text().splitlines()
    ]


def executor(scope, target_model):
    raw = demo("make_executor")(scope, target_model)

    def execute(candidate, public_input, **kwargs):
        assert set(public_input) == {"left", "right"}
        assert "human_rationale" not in str((candidate, public_input))
        CALLS.append(copy.deepcopy(public_input))
        return raw(candidate, public_input, **kwargs)

    execute.identity = copy.deepcopy(raw.identity)
    return execute


def fixed_executor(scope, target_model):
    return executor(
        scope,
        {
            "provider": "synthetic",
            "model": "deterministic-pairwise",
            "backend": "synthetic",
            "options": {},
        },
    )


def generic_evidence_executor(scope, target_model):
    execute = executor(scope, target_model)

    def generic(candidate, public_input, **kwargs):
        result = execute(candidate, public_input, **kwargs)
        result["evidence"] = {"id": kwargs["execution_id"]}
        return result

    generic.identity = copy.deepcopy(execute.identity)
    return generic


def failed_executor(scope, target_model):
    def execute(*args, **kwargs):
        raise TimeoutError("constructed transport failure")

    execute.identity = copy.deepcopy(target_model)
    return execute


def runtime_identity():
    return {"executor_version": RUNTIME_VERSION}


def frozen_model_identity():
    return {
        "engine": {
            "provider": "synthetic",
            "model": "deterministic-pairwise",
            "backend": "synthetic",
        },
        "reasoning": "medium",
    }


def promotion(result):
    VALIDATION_READS.append("protected")
    return {"accepted": False, "status": "measured", "candidate": result}


def ref(name):
    return __name__ + ":" + name


def recipe(tmp_path):
    value = load_pipeline_config(EXAMPLES / "classification.yaml").data
    value["run"]["output"] = str(tmp_path)
    value["task"]["options"]["dataset"] = {"loader": ref("dataset")}
    value["candidate"]["options"]["setup"] = {
        "factory": ref("source_setup"),
        "returns": {"workspace": 3, "incumbent": 4, "baseline": 1},
    }
    value["execution"]["options"]["executor"] = {
        "factory": ref("executor"),
        "inject": {"scope": "workspace", "target_model": "target_model"},
    }
    value["execution"]["options"]["identity"] = {"factory": ref("runtime_identity")}
    return value


def bind(value):
    config = parse_pipeline_config(value, base_dir=EXAMPLES)
    task = create_classification_task(
        config, {"output": Path(config.run["output"]), "resume": False}
    )
    return config, task


def changed(task):
    files = task.artifact_adapter.files(task.incumbent)
    files["prompt.py"] = "POLICY = 'compare'\n"
    return task.artifact_adapter.rebuild(task.incumbent, files)


@pytest.fixture(autouse=True)
def reset(tmp_path, monkeypatch):
    global RUNTIME_VERSION
    RUNTIME_VERSION = 1
    CALLS.clear()
    DATA_READS.clear()
    VALIDATION_READS.clear()
    # The example measures a real target revision, independent of whether these
    # tests came from a Git checkout or an immutable installed-wheel archive.
    root = tmp_path / "target-source"
    examples = root / "tests/fixtures/legacy_examples/workflows/fixed"
    examples.mkdir(parents=True)
    for name in ("classification_demo.py", "classification.yaml", "classification_data.jsonl"):
        shutil.copyfile(EXAMPLES / name, examples / name)
    command = ["git", "-C", str(root)]
    subprocess.run([*command, "init", "-q"], check=True, capture_output=True)
    subprocess.run([*command, "add", "."], check=True, capture_output=True)
    subprocess.run(
        [
            *command,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-qm",
            "Freeze classification target fixture",
        ],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr(sys.modules[__name__], "EXAMPLES", examples)


def test_public_yaml_measures_real_subprocess_changes_and_keeps_guidance_private(tmp_path):
    value = load_pipeline_config(EXAMPLES / "classification.yaml").data
    value["run"]["output"] = str(tmp_path)
    _, task = bind(value)
    batch = SearchBatch("train", task.task_ids)
    before = task.run_trial.run(
        task.incumbent, candidate_id="parent", parent_id=None, timeout_s=20, batch=batch
    )
    candidate = changed(task)
    after = task.run_trial.run(
        candidate, candidate_id="changed", parent_id="parent", timeout_s=20, batch=batch
    )
    assert before.score == pytest.approx(1 / 3)
    assert after.score == pytest.approx(1)
    report = task.feedback(after)
    assert report["examples"][0]["training_guidance"]["human_rationale"]["text"]
    for sample in report["examples"]:
        assert set(sample["public_input"]) == {"left", "right"}
        for execution in sample["executions"]:
            assert "human_rationale" not in str(execution["evidence"]["calls"])
    assert len(task.run_trial.reports) == 2
    assert task.promotion is None and VALIDATION_READS == []


def test_existing_seven_item_setup_and_configured_loader_are_composed(tmp_path):
    _, task = bind(recipe(tmp_path))
    assert DATA_READS == ["train"]
    report = task.run_trial.measure(
        changed(task), task.task_ids, execution_id="changed", timeout_s=20
    )
    assert report["metrics"]["balanced_accuracy"] == 1
    assert len(CALLS) == 6
    assert task.identity["runtime"] == {"executor_version": 1}
    assert set(task.identity["bindings"]) == {"setup", "executor", "dataset", "identity"}


def test_changing_declared_target_changes_actual_execution(tmp_path):
    value = recipe(tmp_path)
    value["models"]["target"]["model"] = "always-same"
    _, task = bind(value)
    report = task.run_trial.measure(
        changed(task), task.task_ids, execution_id="other-model", timeout_s=20
    )
    assert report["metrics"]["balanced_accuracy"] == pytest.approx(1 / 3)
    for sample in report["examples"]:
        call = sample["executions"][0]["evidence"]["calls"][0]
        assert call["model_identity"]["model"] == "always-same"


def test_frozen_executor_rejects_ignored_model_override_before_reading_data(tmp_path):
    value = recipe(tmp_path)
    value["models"]["target"]["model"] = "always-same"
    value["execution"]["options"]["executor"]["factory"] = ref("fixed_executor")
    with pytest.raises(ValueError, match="models.target.model"):
        bind(value)
    assert DATA_READS == [] and CALLS == []


def test_nested_frozen_identity_projection_refuses_reasoning_override(tmp_path):
    value = recipe(tmp_path)
    value["models"]["target"]["options"] = {"reasoning_effort": "high"}
    value["execution"]["options"]["executor"]["factory"] = ref("fixed_executor")
    value["execution"]["options"]["model_identity"] = {
        "factory": ref("frozen_model_identity"),
        "fields": {
            "provider": ["engine", "provider"],
            "model": ["engine", "model"],
            "backend": ["engine", "backend"],
            "options.reasoning_effort": ["reasoning"],
        },
    }
    with pytest.raises(ValueError, match="reasoning_effort"):
        bind(value)
    assert DATA_READS == [] and CALLS == []


def test_missing_effective_model_identity_fails_before_measurement(tmp_path, monkeypatch):
    value = recipe(tmp_path)
    from alphahebe.workflows.fixed.tasks import classification

    original = classification.call_factory

    def no_identity(spec, context):
        result = original(spec, context)
        if spec.get("factory") == ref("executor"):
            del result.identity
        return result

    monkeypatch.setattr(classification, "call_factory", no_identity)
    with pytest.raises(ValueError, match="effective executor model identity"):
        bind(value)
    assert DATA_READS == [] and CALLS == []


def test_transport_failure_aborts_without_scoring_zero(tmp_path):
    value = recipe(tmp_path)
    value["execution"]["options"]["executor"]["factory"] = ref("failed_executor")
    _, task = bind(value)
    with pytest.raises(TimeoutError, match="transport failure"):
        task.run_trial.run(
            task.incumbent,
            candidate_id="broken",
            parent_id=None,
            timeout_s=20,
            batch=SearchBatch("train", task.task_ids),
        )
    assert task.run_trial.reports == []


def test_jsonl_fields_are_declared_without_task_schema_guesses(tmp_path):
    path = tmp_path / "tasks.jsonl"
    rows = dataset()
    path.write_text(
        "".join(
            json.dumps(
                {
                    "key": row.task_id,
                    "request": row.public_input,
                    "supervision": {"answer": row.label, "guidance": row.training_guidance},
                }
            )
            + "\n"
            for row in rows
        )
    )
    value = recipe(tmp_path / "output")
    value["task"]["options"]["dataset"] = {
        "path": str(path),
        "fields": {
            "task_id": "key",
            "public_input": "request",
            "label": ["supervision", "answer"],
            "training_guidance": ["supervision", "guidance"],
        },
    }
    _, task = bind(value)
    assert task.task_ids == tuple(row.task_id for row in rows)
    assert task.run_trial.examples[rows[0].task_id].training_guidance == rows[0].training_guidance


def test_promotion_binding_is_not_called_or_validation_loaded_during_search(tmp_path):
    value = recipe(tmp_path)
    value["acceptance"] = {
        "promotion": "independent",
        "options": {"promotion": {"factory": ref("promotion"), "inject": {"result": "result"}}},
    }
    _, task = bind(value)
    assert VALIDATION_READS == []
    assert task.promotion("frozen-candidate")["accepted"] is False
    assert VALIDATION_READS == ["protected"]


def test_enabled_promotion_without_binding_fails_loudly(tmp_path):
    value = recipe(tmp_path)
    value["acceptance"] = {"promotion": "independent"}
    with pytest.raises(ValueError, match="protected binding"):
        bind(value)
    assert VALIDATION_READS == [] and CALLS == []


def test_runtime_identity_change_prevents_receipt_reuse(tmp_path):
    global RUNTIME_VERSION
    value = recipe(tmp_path)
    _, task = bind(value)
    kwargs = dict(
        candidate_id="baseline",
        parent_id=None,
        timeout_s=20,
        batch=SearchBatch("train", task.task_ids),
    )
    feedback = task.run_trial.run(task.incumbent, **kwargs)
    measured = len(CALLS)
    RUNTIME_VERSION = 2
    _, different = bind(value)
    with pytest.raises(ValueError, match="identity|Identity"):
        different.run_trial.restore_trial(different.incumbent, feedback=feedback, **kwargs)
    assert len(CALLS) == measured


@pytest.mark.parametrize("generic_evidence", [False, True])
def test_optimizer_lifecycle_uses_configured_classification_binding(tmp_path, generic_evidence):
    pytest.importorskip("gepa")
    value = recipe(tmp_path)
    if generic_evidence:
        value["execution"]["options"]["executor"]["factory"] = ref("generic_evidence_executor")
    _, task = bind(value)

    assert task.feedback_identity == {"projection": "classification-compact.v2"}

    class Session:
        identity = {"backend": "constructed-classification-protocol-test"}

        def run(self, prompt, *, system_prompt, skills, tools, on_event):
            handlers = {tool.name: tool.handler for tool in tools}
            handlers["evaluate_candidate"]({"candidate_id": "baseline"})
            step = handlers["begin_parent_iteration"]({"parent_id": "baseline"})
            if generic_evidence:
                for sample in step["evidence"]["examples"]:
                    assert "observation" in sample["executions"][0]["evidence"]
                    assert "calls" not in sample["executions"][0]["evidence"]
            diagnosis = handlers["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": step["evidence"]["evidence_ids"],
                    "finding": "The prompt always selects same.",
                    "hypothesis": "A general comparison rule improves non-equal cases.",
                    "proposed_change": "Switch the prompt policy to compare.",
                    "validation_plan": "Measure the identical synthetic training tasks.",
                }
            )["diagnosis_id"]
            candidate = handlers["propose_candidate"](
                {
                    "parent_id": "baseline",
                    "files": task.artifact_adapter.files(changed(task)),
                    "diagnosis_id": diagnosis,
                    "rationale": "Use a general comparison rule",
                }
            )["candidate_id"]
            handlers["evaluate_candidate"]({"candidate_id": candidate})
            assert (
                handlers["begin_parent_iteration"]({"parent_id": candidate})["reason"]
                == "max_iterations"
            )
            return OptimizerSessionResult("done", {}, (), self.identity)

    optimizer = AgentWorkflowOptimizer(
        method="meta-harness",
        session=Session(),
        artifact_adapter=task.artifact_adapter,
        objective="Improve synthetic classification",
        feedback=task.feedback,
        feedback_identity=task.feedback_identity,
        read_only_context=task.read_only_context,
        gepa_config=GEPASearchConfig(
            task.task_ids,
            task.task_ids,
            len(task.task_ids),
            use_merge=False,
            max_iterations=1,
            module_selector="all",
        ),
        search_config=RevisionSearchConfig("feedback-only", 0),
        termination_mode="controller",
    )
    result = optimizer.optimize(task.incumbent, budget=TrialBudget(10), run_trial=task.run_trial)
    assert result.candidate_config.files["prompt.py"] == b"POLICY = 'compare'\n"
    assert VALIDATION_READS == []


def test_feedback_source_change_invalidates_execution_identity(tmp_path):
    source = tmp_path / "feedback.py"
    body = (
        "from alphahebe.integrations.bindings.classification_search "
        "import compact_classification_feedback\n"
        "def bind():\n    return compact_classification_feedback\n"
    )
    source.write_text(body)
    value = recipe(tmp_path / "output")
    value["task"]["options"].update(
        feedback={"factory": str(source) + ":bind"},
        feedback_identity={"projection": "synthetic-feedback"},
    )
    _, task = bind(value)
    kwargs = dict(
        candidate_id="baseline",
        parent_id=None,
        timeout_s=20,
        batch=SearchBatch("train", task.task_ids),
    )
    measured = task.run_trial.run(task.incumbent, **kwargs)
    source.write_text(body + "# changed projection implementation\n")
    _, changed_task = bind(value)
    assert changed_task.identity != task.identity
    calls = len(CALLS)
    with pytest.raises(ValueError, match="identity|Identity"):
        changed_task.run_trial.restore_trial(changed_task.incumbent, feedback=measured, **kwargs)
    assert len(CALLS) == calls


def test_enabled_promotion_source_is_fingerprinted_without_importing_it(tmp_path):
    source = tmp_path / "protected_promotion.py"
    body = (
        "raise RuntimeError('Protected module must not load before search freezes')\n"
        "def promote(result):\n    return {'status': 'measured', 'accepted': False}\n"
    )
    source.write_text(body)
    value = recipe(tmp_path / "output")
    value["acceptance"] = {
        "promotion": "independent",
        "options": {
            "promotion": {"factory": str(source) + ":promote", "inject": {"result": "result"}}
        },
    }
    _, task = bind(value)
    assert "promotion" in task.identity["bindings"]
    assert VALIDATION_READS == []
    source.write_text(body.replace("False", "True"))
    _, changed_task = bind(value)
    assert task.identity != changed_task.identity
    assert VALIDATION_READS == []
    with pytest.raises(RuntimeError, match="Protected module must not load"):
        changed_task.promotion("frozen-candidate")


@pytest.mark.parametrize("option", ["promotion", "unknown"])
def test_disabled_acceptance_rejects_options_without_resolving_them(tmp_path, option):
    value = recipe(tmp_path)
    value["acceptance"] = {
        "promotion": "disabled",
        "options": {option: {"factory": "missing_protected_module:promote"}},
    }
    with pytest.raises(ValueError, match="acceptance"):
        bind(value)
    assert DATA_READS == [] and CALLS == [] and VALIDATION_READS == []


def executor_model_identity(executor):
    return executor.identity


def test_identity_probe_can_inspect_the_composed_executor(tmp_path):
    value = recipe(tmp_path)
    value["execution"]["options"]["model_identity"] = {
        "factory": ref("executor_model_identity"),
        "inject": {"executor": "executor"},
    }
    _, task = bind(value)
    assert task.identity["target_model"]["model"] == "deterministic-pairwise"
    assert task.candidate_kind == "source"


def test_yaml_classification_runs_extra_admission_and_caller_edit_policy(tmp_path):
    import hashlib

    import yaml

    from alphahebe.workflows.fixed.runtime import run_pipeline

    value = recipe(tmp_path / "run")
    value["task"]["options"]["edit_policy"] = {
        "text_files": ["prompt.py"],
        "rewrite_fraction": 0.01,
        "instructions": "Explain prompt changes using the measured training evidence.",
    }
    value["search"].update(
        method="meta-harness",
        iterations=1,
        max_trials=10,
        controller_session_rollover=False,
        revision={"strategy": "sequential-repair", "max_revisions": 0},
        scoring={
            "quality_direction": "maximize",
            "quality_bounds": [0, 1],
            "quality_weight": 1,
            "repair_weight": 0,
            "extra_weight": 1,
            "extra_mode": "net-improvement",
        },
        batches={
            "reflection_size": 3,
            "extra_size": 3,
            "module_selector": "all",
            "use_merge": False,
        },
    )
    # This fixture starts from a compiled recipe. Re-declare the equivalent
    # legacy input at the boundary rather than mixing two authorities.
    value.pop("strategies")
    path = tmp_path / "classification.yaml"
    path.write_text(yaml.safe_dump(value))

    class Session:
        identity = {"backend": "constructed-yaml-classification-edit-policy"}

        def run(self, prompt, *, system_prompt, skills, tools, on_event):
            assert value["task"]["options"]["edit_policy"]["instructions"] in system_prompt
            handlers = {tool.name: tool.handler for tool in tools}
            handlers["evaluate_candidate"]({"candidate_id": "baseline"})
            step = handlers["begin_parent_iteration"]({"parent_id": "baseline"})
            refs = step["evidence"]["evidence_ids"]
            diagnosis = handlers["record_diagnosis"](
                {
                    "candidate_id": "baseline",
                    "evidence_ids": refs,
                    "finding": "The baseline always predicts same.",
                    "hypothesis": "Compare the public pairwise observations.",
                    "proposed_change": "Replace the prompt policy with comparison.",
                    "validation_plan": "Measure reflection and extra tasks.",
                }
            )["diagnosis_id"]
            files = copy.deepcopy(handlers["read_candidate"]({"candidate_id": "baseline"})["files"])
            files["prompt.py"] = "POLICY = 'compare'\n"
            args = {
                "parent_id": "baseline",
                "files": files,
                "diagnosis_id": diagnosis,
                "rationale": "Use the public comparison rule",
            }
            rejected = handlers["propose_candidate"](args)
            assert rejected["status"] == "rejected"
            assert "edit_justifications" in rejected["error"]
            args["edit_justifications"] = {
                "prompt.py": {
                    "affected_requirements": "Change the comparison policy.",
                    "reason": "Measured non-equal inputs were classified as same.",
                    "replacement_or_why_safe": "Use the comparison result for all classes.",
                    "evidence_ids": refs,
                }
            }
            candidate = handlers["propose_candidate"](args)["candidate_id"]
            measured = handlers["evaluate_candidate"]({"candidate_id": candidate})
            assert measured["admission"]["accepted"]
            assert measured["search_score"]["extra_count"] == 3
            assert measured["search_score"]["extra_net_fraction"] > 0
            assert (
                handlers["begin_parent_iteration"]({"parent_id": candidate})["reason"]
                == "max_iterations"
            )
            return OptimizerSessionResult("done", {}, (), self.identity)

    result = run_pipeline(path, session=Session())
    assert result["selected"] == "candidate-0001"
    assert result["search_score"] == 1
    assert result["acceptance"]["status"] == "disabled"
    record = json.loads((tmp_path / "run" / "private" / "search-result.json").read_text())
    chosen = record["candidates"][result["selected"]]
    assert chosen["search_score"]["extra_count"] == 3
    assert (
        chosen["edit_audit"]["files"]["prompt.py"]["after_sha256"]
        == hashlib.sha256(chosen["files"]["prompt.py"].encode()).hexdigest()
    )
    assert DATA_READS == ["train"]
    assert VALIDATION_READS == []

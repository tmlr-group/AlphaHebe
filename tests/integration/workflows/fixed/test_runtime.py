"""YAML-driven effect, ranking, acceptance and recovery checks with real receipts."""

import copy
import json
import os
from pathlib import Path

import pytest
import yaml

from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult
from alphahebe.workflows.fixed.config import load_pipeline_config
from alphahebe.workflows.fixed.runtime import run_pipeline
from alphahebe.workflows.fixed.task import call_factory, check_target_identity, factory_identity

EXAMPLES = Path(__file__).resolve().parents[4] / "tests/fixtures/legacy_examples/workflows/fixed"


class Session:
    identity = {"backend": "synthetic-numeric-pipeline"}

    def __init__(self, kind):
        self.kind = kind
        self.calls = 0

    def run(self, prompt, *, system_prompt, skills, tools, on_event):
        self.calls += 1
        tools = {tool.name: tool.handler for tool in tools}
        tools["evaluate_candidate"]({"candidate_id": "baseline"})
        step = tools["begin_parent_iteration"]({"parent_id": "baseline"})
        diagnosis = tools["record_diagnosis"](
            {
                "candidate_id": "baseline",
                "evidence_ids": step["evidence"]["evidence_ids"],
                "finding": "The measured value is distant from the public target",
                "hypothesis": "Move x to the target",
                "proposed_change": "Change x",
                "validation_plan": "Measure the raw objective",
            }
        )["diagnosis_id"]

        def files(x):
            if self.kind == "prompt":
                return {"prompt.txt": str(x)}
            return {
                "agent.json": json.dumps(
                    {"name": "numeric-demo", "version": "1", "config": {"x": x}}
                )
            }

        candidate = tools["propose_candidate"](
            {
                "parent_id": "baseline",
                "files": files(2),
                "diagnosis_id": diagnosis,
                "rationale": "Measured hypothesis",
            }
        )["candidate_id"]
        assert (
            tools["evaluate_candidate"]({"candidate_id": candidate})["status"] == "repair_required"
        )
        for x in (3, 4):
            candidate = tools["revise_candidate"](
                {
                    "candidate_id": candidate,
                    "files": files(x),
                    "rationale": "Measured revision",
                }
            )["candidate_id"]
            tools["evaluate_candidate"]({"candidate_id": candidate})
        assert tools["begin_iteration"]({})["reason"] == "max_iterations"
        return OptimizerSessionResult("done", {}, (), self.identity)


def recipe(tmp_path, *, kind="configuration", promotion=True):
    data = yaml.safe_load((EXAMPLES / "numeric.yaml").read_text())
    data["run"]["output"] = str(tmp_path / "run")
    data["candidate"]["kind"] = kind
    if kind == "prompt":
        data["candidate"]["options"]["factory"] = {
            "factory": str(EXAMPLES / "numeric_demo.py") + ":prompt_setup"
        }
    for block in (
        data["task"]["options"]["dataset"],
        data["candidate"]["options"]["factory"],
        data["execution"]["options"]["executor"],
        data["acceptance"]["options"]["promotion"],
    ):
        if block["factory"].startswith("numeric_demo.py:"):
            block["factory"] = str(EXAMPLES / block["factory"])
    if not promotion:
        data["acceptance"] = {"promotion": "disabled"}
    path = tmp_path / "pipeline.yaml"
    path.write_text(yaml.safe_dump(data))
    return path, data


@pytest.mark.parametrize("kind", ["configuration", "prompt"])
def test_yaml_numeric_pipeline_full_revisions_and_receipt_only_resume(tmp_path, kind):
    path, data = recipe(tmp_path, kind=kind)
    session = Session(kind)
    result = run_pipeline(path, session=session)
    assert result["selected"] == "candidate-0001"
    assert result["search_score"] == 10
    assert result["trials_used"] == 6
    assert result["acceptance"]["status"] == "passed"
    assert session.calls == 1
    record = json.loads((tmp_path / "run" / "private" / "search-result.json").read_text())
    proposed = [row for row in record["candidates"].values() if row.get("parent")]
    assert proposed
    for row in proposed:
        assert row["edit_audit"]["files"] == {}
        assert row["search_score"]["extra_count"] is None
        assert row["preservation_audit"]["status"] == "not_run"
    data["run"]["resume"] = True
    path.write_text(yaml.safe_dump(data))
    replay = run_pipeline(path, session=session)
    assert replay == result
    assert session.calls == 1


def test_changed_config_refuses_resume_before_execution(tmp_path):
    path, data = recipe(tmp_path)
    session = Session("configuration")
    run_pipeline(path, session=session)
    data["run"]["resume"] = True
    data["search"]["scoring"]["quality_direction"] = "maximize"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="configuration changed"):
        run_pipeline(path, session=session)
    assert session.calls == 1


def test_bound_source_content_changes_are_loaded_and_fingerprinted(tmp_path):
    source = tmp_path / "bindings.py"
    source.write_text("def value():\n    return 1\n")
    spec = {"factory": str(source) + ":value"}
    first = factory_identity(spec)
    assert call_factory(spec, {}) == 1
    source.write_text("def value():\n    return 123\n")
    assert factory_identity(spec) != first
    assert call_factory(spec, {}) == 123


def test_target_binding_rejects_ignored_model_settings():
    requested = {
        "provider": "test",
        "model": "new-model",
        "backend": "service",
        "options": {"reasoning_effort": "high"},
    }
    with pytest.raises(ValueError, match="effective model identity"):
        check_target_identity(requested, None)
    effective = copy.deepcopy(requested)
    check_target_identity(requested, effective)
    effective["options"]["reasoning_effort"] = "medium"
    with pytest.raises(ValueError, match="reasoning_effort"):
        check_target_identity(requested, effective)


def test_adapter_typo_fails_before_optimizer_call(tmp_path):
    path, data = recipe(tmp_path)
    data["task"]["adapter"] = "unknown"
    path.write_text(yaml.safe_dump(data))
    session = Session("configuration")
    with pytest.raises(ValueError, match="Unknown task adapter"):
        run_pipeline(load_pipeline_config(path), session=session)
    assert session.calls == 0


def test_same_size_same_mtime_bindings_never_reuse_stale_bytecode(tmp_path):
    source = tmp_path / "bindings.py"
    source.write_text("def value():\n    return 1\n")
    stat = source.stat()
    spec = {"factory": str(source) + ":value"}
    assert call_factory(spec, {}) == 1
    before = factory_identity(spec)
    source.write_text("def value():\n    return 2\n")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert factory_identity(spec) != before
    assert call_factory(spec, {}) == 2


def test_initial_preflight_failure_resumes_before_spending_any_search(tmp_path, monkeypatch):
    from alphahebe.workflows.fixed import runtime

    path, data = recipe(tmp_path)
    attempts = []

    class PreflightSession(Session):
        def __init__(self, config):
            super().__init__("configuration")

        def preflight(self):
            attempts.append("preflight")
            if len(attempts) == 1:
                raise RuntimeError("temporary authentication configuration")

        def run(self, *args, **kwargs):
            attempts.append("search")
            return super().run(*args, **kwargs)

    monkeypatch.setattr(runtime, "PiOptimizerSession", PreflightSession)
    with pytest.raises(RuntimeError, match="temporary authentication"):
        run_pipeline(path)
    assert attempts == ["preflight"]
    assert not (tmp_path / "run/private/search.json").exists()
    data["run"]["resume"] = True
    path.write_text(yaml.safe_dump(data))
    result = run_pipeline(path)
    assert result["selected"] == "candidate-0001"
    assert attempts == ["preflight", "preflight", "search"]

    # Sealed replay consumes receipts even if current credentials have become unusable.
    def forbidden_preflight(self):
        pytest.fail("Completed receipt replay must not read credentials")

    monkeypatch.setattr(PreflightSession, "preflight", forbidden_preflight)
    assert run_pipeline(path) == result


def test_lost_main_journal_after_effects_is_never_reinitialized(tmp_path):
    path, data = recipe(tmp_path)
    session = Session("configuration")
    run_pipeline(path, session=session)
    (tmp_path / "run/private/search.json").unlink()
    data["run"]["resume"] = True
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(FileNotFoundError, match="Search resume journal is missing"):
        run_pipeline(path, session=session)
    assert session.calls == 1


def test_wrong_declared_candidate_kind_fails_before_optimizer(tmp_path):
    path, data = recipe(tmp_path)
    data["candidate"]["kind"] = "source"
    path.write_text(yaml.safe_dump(data))
    session = Session("configuration")
    with pytest.raises(ValueError, match="candidate kind"):
        run_pipeline(path, session=session)
    assert session.calls == 0


def test_binding_fingerprint_does_not_import_protected_parent(tmp_path, monkeypatch):
    package = tmp_path / "protected_binding_package"
    package.mkdir()
    (package / "__init__.py").write_text('raise RuntimeError("protected import")\n')
    (package / "promotion.py").write_text("def promote(): return True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    identity = factory_identity("protected_binding_package.promotion:promote")
    assert len(identity["sha256"]) == 64
    import sys

    assert "protected_binding_package" not in sys.modules


def test_output_inside_framework_package_rejected_before_mutation(tmp_path):
    from alphahebe.workflows.fixed import runtime

    path, data = recipe(tmp_path)
    output = Path(runtime.__file__).parent / "forbidden-run-artifacts"
    data["run"]["output"] = str(output)
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="outside the framework package"):
        run_pipeline(path, session=Session("configuration"))
    assert not output.exists()


def test_only_terminal_journal_skips_optimizer_preflight(tmp_path):
    from alphahebe.runs.search_journal import SearchJournal
    from alphahebe.workflows.fixed.runtime import _completed_search

    path = tmp_path / "search.json"
    journal = SearchJournal(path, {"fixture": "preflight"})
    journal.call({"tool": "finished"}, lambda: {"score": 1})
    assert not _completed_search(path)
    journal.complete({"selected": "candidate"})
    assert _completed_search(path)

    empty_path = tmp_path / "empty-terminal.json"
    empty = SearchJournal(empty_path, {"fixture": "sealed-empty"})
    empty.complete({"selected": "baseline"})
    assert _completed_search(empty_path)

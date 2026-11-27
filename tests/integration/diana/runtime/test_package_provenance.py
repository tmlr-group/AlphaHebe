"""Trusted provider bytes, development evidence and pre-execution drift checks."""

import copy
import json
from importlib.resources import files

import pytest

from alphahebe.integrations.diana.models.evaluation import DianaModelEvaluator
from alphahebe.integrations.diana.optimization.optimize import _envelopes
from alphahebe.integrations.diana.runtime import provenance, worker
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.evaluation.recording import RepositoryEvidenceCollector


@pytest.fixture
def measured(monkeypatch):
    anchor = json.loads(
        files("alphahebe.integrations.diana").joinpath("provenance-anchor.json").read_text()
    )
    result = {
        "install_kind": "source",
        "revision": anchor["commit"],
        "dirty": False,
        "files": copy.deepcopy(anchor["source_files"]),
        "package_sha256": provenance._digest(anchor["source_files"]),
        "record_verified": False,
    }
    monkeypatch.setattr(provenance, "measure_package", lambda *_: result)
    return result, anchor


def test_verified_source_and_wheel_use_independent_trusted_layouts(measured):
    result, anchor = measured
    source = provenance.verify_runtime()
    assert source["installation"] == "source"
    result.update(
        install_kind="wheel",
        revision=None,
        dirty=None,
        record_verified=True,
        files=anchor["wheel_files"],
        package_sha256=provenance._digest(anchor["wheel_files"]),
    )
    wheel = provenance.verify_runtime()
    assert wheel["installation"] == "wheel"
    assert wheel["anchor_digest"] == source["anchor_digest"]
    assert wheel["commit"] == source["commit"] == anchor["commit"]
    assert "package_origin" not in wheel


@pytest.mark.parametrize("kind", ["source", "wheel"])
@pytest.mark.parametrize("mutation", ["changed", "missing", "extra"])
def test_consistent_but_untrusted_package_bytes_are_rejected(measured, kind, mutation):
    result, anchor = measured
    result.update(install_kind=kind, record_verified=kind == "wheel")
    result["files"] = copy.deepcopy(anchor[kind + "_files"])
    if mutation == "changed":
        result["files"]["__init__.py"] = "0" * 64
    elif mutation == "missing":
        del result["files"]["__init__.py"]
    else:
        result["files"]["foreign.py"] = "0" * 64
    # A forged wheel can update its own RECORD and content digest consistently.
    result["package_sha256"] = provenance._digest(result["files"])
    with pytest.raises(RuntimeError, match="bytes differ from the trusted pin"):
        provenance.verify_runtime()


def test_source_snapshot_records_dirty_content_without_authorizing_release(measured):
    result, _ = measured
    result.update(dirty=True, revision="1" * 40, package_sha256="2" * 64)
    snapshot = provenance.verify_runtime(mode="source_snapshot")
    assert snapshot["source"] == {"commit": "1" * 40, "dirty": True}
    assert snapshot["code_digest"] == "2" * 64
    assert snapshot["mode"] == "source_snapshot"
    with pytest.raises(RuntimeError, match="approved Diana package pin"):
        provenance.verify_runtime()
    result["install_kind"] = "wheel"
    with pytest.raises(RuntimeError, match="source checkout"):
        provenance.verify_runtime(mode="source_snapshot")


def test_dirty_trusted_revision_remains_rejected_for_verified_execution(measured):
    result, _ = measured
    result["dirty"] = True
    with pytest.raises(RuntimeError, match="must be clean"):
        provenance.verify_runtime()


def test_runtime_drift_is_rejected_before_loading_native_runner(monkeypatch):
    monkeypatch.setattr(worker, "verify_runtime", lambda **_: {"code_digest": "current"})
    monkeypatch.setattr(worker, "implementation_identity", lambda: {})
    monkeypatch.setattr(worker, "plugin_identity", lambda _: {})
    with pytest.raises(RuntimeError, match="runtime changed"):
        worker.run_request(
            {"implementation": {}, "plugin_code": {}, "runtime": {"code_digest": "previous"}}
        )


def test_development_snapshot_cannot_enter_protected_promotion():
    settings = {"benchmark_name": "fixture", "scorer_name": "fixture"}
    envelope = EvaluationEnvelope(settings, provenance_mode="source_snapshot")
    assert envelope.public_identity()["promotion_eligible"] is False
    with pytest.raises(ValueError, match="cannot authorize protected promotion"):
        RepositoryEvidenceCollector(
            None, None, run_id="fixture", authority="promotion", envelope=envelope.public_identity()
        )
    with pytest.raises(ValueError, match="requires verified provenance"):
        DianaModelEvaluator(None, None, envelope, task_ids=("fixture",), max_new_tokens=1)
    with pytest.raises(ValueError, match="requires verified provenance"):
        _envelopes(
            {
                "search": {"configuration": settings},
                "promotion": {"configuration": settings, "provenance_mode": "source_snapshot"},
            }
        )

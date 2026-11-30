"""Trusted provider bytes, development evidence and pre-execution drift checks."""

import copy
import hashlib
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
        files("alphahebe.integrations.diana").joinpath(provenance.ACTIVE_APPROVAL).read_text()
    )["anchor"]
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


@pytest.mark.parametrize(
    "name,expected",
    [
        ("pin.json", "c1b7100f7c4bbdbc174c583b64b1f9a2f6a466e2bf007694fb8940194594c4a8"),
        (
            "provenance-anchor.json",
            "aef75b24268a69939580d092282766fde572dfe09b3f5dfddfdc0d3dd0223679",
        ),
        (
            "approval-20261128.json",
            "61308504d4ec1b6d7b27e13756a2e0a0d496ac760decb708153976311e99d527",
        ),
        (
            "approval-20261129-11b8b4d2.json",
            "5f43040cee2735261f1b0b862e31d5761c9069fadd33c6be323a029552d5a673",
        ),
        (
            "approval-20261129-5aee6956.json",
            "50c4f3035ae984583521d3960b5e80ffaf5a422321a075a7e91de28a277017ed",
        ),
        (
            "approval-20261129-d0c6a5e2.json",
            "dfc544dec87ec74ea564bc701d5090cdf214f3ae750677b58a59e5071b2672e3",
        ),
        (
            "approval-20261129-b3872286.json",
            "062af7cc61a9dc302aba5a12f8623751fde3610d68e545db70b394bfab46e7a4",
        ),
    ],
)
def test_historical_trust_records_are_preserved(name, expected):
    data = files("alphahebe.integrations.diana").joinpath(name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == expected


@pytest.mark.parametrize("content", [None, "{", '{"schema": 1, "schema": 2}', "[]", "{}"])
def test_missing_or_corrupt_active_approval_never_falls_back(tmp_path, monkeypatch, content):
    resources = files("alphahebe.integrations.diana")
    for name in (
        "pin.json",
        "provenance-anchor.json",
        "approval-20261128.json",
        "approval-20261129-11b8b4d2.json",
        "approval-20261129-5aee6956.json",
        "approval-20261129-d0c6a5e2.json",
        "approval-20261129-b3872286.json",
    ):
        (tmp_path / name).write_bytes(resources.joinpath(name).read_bytes())
    if content is not None:
        (tmp_path / provenance.ACTIVE_APPROVAL).write_text(content)
    monkeypatch.setattr(provenance, "files", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="[Aa]pproved runtime record"):
        provenance.verify_runtime()


@pytest.mark.parametrize(
    "mutation", ["repository", "commit", "schema", "empty_map", "path", "digest"]
)
def test_invalid_active_anchor_fails_closed(tmp_path, monkeypatch, mutation):
    record = json.loads(
        files("alphahebe.integrations.diana").joinpath(provenance.ACTIVE_APPROVAL).read_text()
    )
    anchor = record["anchor"]
    if mutation == "repository":
        record["pin"]["repository"] = "https://untrusted.example/AlphaDiana.git"
    elif mutation == "commit":
        anchor["commit"] = "0" * 40
    elif mutation == "schema":
        anchor["schema"] = "unreviewed"
    elif mutation == "empty_map":
        anchor["wheel_files"] = {}
    elif mutation == "path":
        anchor["source_files"]["../outside.py"] = "0" * 64
    else:
        anchor["wheel_files"]["__init__.py"] = "unreviewed"
    (tmp_path / provenance.ACTIVE_APPROVAL).write_text(json.dumps(record))
    monkeypatch.setattr(provenance, "files", lambda _: tmp_path)
    with pytest.raises(RuntimeError, match="trust anchor does not match"):
        provenance.verify_runtime()


def test_historical_provider_is_not_an_automatic_fallback(measured):
    measured_package, _ = measured
    legacy = json.loads(
        files("alphahebe.integrations.diana").joinpath("provenance-anchor.json").read_text()
    )
    measured_package.update(
        revision=legacy["commit"],
        files=legacy["source_files"],
        package_sha256=provenance._digest(legacy["source_files"]),
    )
    with pytest.raises(RuntimeError, match="does not match the approved Diana package pin"):
        provenance.verify_runtime()


@pytest.mark.parametrize("kind", ["source", "wheel"])
@pytest.mark.parametrize(
    "record",
    [
        "approval-20261128.json",
        "approval-20261129-11b8b4d2.json",
        "approval-20261129-5aee6956.json",
        "approval-20261129-d0c6a5e2.json",
        "approval-20261129-b3872286.json",
    ],
)
def test_preceding_provider_is_not_an_automatic_fallback(measured, kind, record):
    measured_package, _ = measured
    previous = json.loads(files("alphahebe.integrations.diana").joinpath(record).read_text())[
        "anchor"
    ]
    measured_package.update(
        install_kind=kind,
        revision=previous["commit"] if kind == "source" else None,
        dirty=False if kind == "source" else None,
        record_verified=kind == "wheel",
        files=previous[f"{kind}_files"],
        package_sha256=provenance._digest(previous[f"{kind}_files"]),
    )
    with pytest.raises(RuntimeError, match="(approved Diana package pin|bytes differ)"):
        provenance.verify_runtime()


def test_active_approval_is_bound_to_hebe_implementation_identity(tmp_path, monkeypatch):
    import alphahebe.runs.provenance as implementation

    package = tmp_path / "alphahebe"
    module = package / "runs/provenance.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fixture\n")
    approval = package / "integrations/diana" / provenance.ACTIVE_APPROVAL
    approval.parent.mkdir(parents=True)
    approval.write_text('{"fixture": 1}')
    monkeypatch.setattr(implementation, "__file__", str(module))
    before = implementation.implementation_identity()["code_digest"]
    approval.write_text('{"fixture": 2}')
    assert implementation.implementation_identity()["code_digest"] != before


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

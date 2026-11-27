"""The public native reader is optional, versioned and keeps producer ownership."""

import builtins
import copy
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

import alphahebe
from alphahebe.artifacts.model import PolicyIdentity
from alphahebe.integrations.diana.training.batch_sampling import project_training_batch
from alphahebe.integrations.diana.training.capture import native_capture_type
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan, TokenTurn


def test_capture_import_is_cold_and_missing_provider_refuses(tmp_path):
    root = str(Path(alphahebe.__file__).resolve().parent.parent)
    code = f"""
import importlib.abc
import sys
sys.path.insert(0, {root!r})
attempts = []
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'alphadiana', 'alphaapollo', 'torch'}}:
            attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Forbidden())
from alphahebe.integrations.diana.training.capture import native_capture_type
assert attempts == []
try:
    native_capture_type()
except RuntimeError as error:
    assert 'approved alphahebe[diana]' in str(error)
    assert isinstance(error.__cause__, ModuleNotFoundError)
else:
    raise AssertionError('missing provider was accepted')
assert attempts == ['alphadiana']
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=tmp_path, check=True, timeout=10)


@pytest.mark.parametrize("version", [None, True, "1", 0, 2])
def test_capture_version_refuses_instead_of_private_fallback(monkeypatch, version):
    capture = pytest.importorskip("alphadiana.harness.capture")
    monkeypatch.setattr(capture, "NATIVE_CAPTURE_API_VERSION", version)
    with pytest.raises(RuntimeError, match="API version 1"):
        native_capture_type()


def test_capture_uses_exact_public_type():
    capture = pytest.importorskip("alphadiana.harness.capture")
    assert native_capture_type() is capture.TrainingCapture


def test_transitive_provider_import_error_does_not_fallback(monkeypatch):
    original_import = builtins.__import__
    missing = ModuleNotFoundError(
        "missing optional provider dependency", name="provider_dependency"
    )

    def import_provider(name, *args, **kwargs):
        if name == "alphadiana.harness":
            raise missing
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_provider)
    with pytest.raises(RuntimeError, match="approved alphahebe") as failure:
        native_capture_type()
    assert failure.value.__cause__ is missing


def _projection():
    plan = SamplingPlan(
        "round", PolicyIdentity("a" * 64, "b" * 64, "c" * 64), ("task",), 2, 8, 1.0, 0
    )
    records = []
    for index in range(2):
        records.append(
            {
                "task_id": "task",
                "sample_index": index,
                "score_status": "valid_scored",
                "score": float(index),
                "correct": bool(index),
                "metadata": {
                    "hebe_training": {
                        "schema": "alphadiana.native-training.v1",
                        "harness": "pi",
                        "tokens_native": True,
                        "trajectory_complete": True,
                        "round_id": plan.round_id,
                        "task_id": "task",
                        "sample_index": index,
                        "attempt_id": f"attempt-{index}",
                        "policy": asdict(plan.policy),
                        "sampling_plan": asdict(plan),
                        "termination_reason": "eos",
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                        "turns": [asdict(TokenTurn((1, 2), (3,), (1,), (-0.3,)))],
                    }
                },
            }
        )
    return plan, {
        "manifest": {"samples_independent": True, "num_samples": 2, "expected_task_ids": ["task"]},
        "records": records,
    }


def test_public_projection_preserves_private_calls_omission_and_original_metadata():
    pytest.importorskip("alphadiana.harness.capture")
    plan, output = _projection()
    original = copy.deepcopy(output)
    batch = project_training_batch(plan, output, algorithm="grpo")
    assert len(batch.samples) == 2
    assert batch.samples[0].turns[0].response_token_ids == (3,)
    assert output == original
    assert all("calls" not in row["metadata"]["hebe_training"] for row in output["records"])


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("schema", "alphadiana.native-training.v2", "unsupported or incomplete"),
        ("usage", {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4}, "usage"),
        ("attempt_id", "", "attempt_id"),
        ("task_id", "other-task", "scored row"),
        ("sample_index", 1, "scored row"),
    ],
)
def test_invalid_native_record_is_not_projected(field, value, match):
    pytest.importorskip("alphadiana.harness.capture")
    plan, output = _projection()
    output["records"][0]["metadata"]["hebe_training"][field] = value
    with pytest.raises(ValueError, match=match):
        project_training_batch(plan, output, algorithm="grpo")


def test_hebe_owned_schema_less_capture_does_not_require_native_reader(monkeypatch):
    from alphahebe.integrations.diana.training import batch_sampling as sampling

    def forbidden():
        raise AssertionError("Hebe's own producer must not use the Diana-native parser")

    monkeypatch.setattr(sampling, "native_capture_type", forbidden)
    plan, output = _projection()
    for row in output["records"]:
        capture = row["metadata"]["hebe_training"]
        for field in ("schema", "harness", "attempt_id", "usage", "termination_reason"):
            capture.pop(field)
    assert len(project_training_batch(plan, output, algorithm="grpo").samples) == 2

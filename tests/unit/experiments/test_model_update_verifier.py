"""Streaming model-update evidence rejects unchanged and adapter-only exports."""

from __future__ import annotations

import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def verifier() -> dict:
    script = Path(__file__).parents[3] / "scripts" / "verify_model_update.py"
    return runpy.run_path(str(script), run_name="alphahebe_model_update_verifier_test")


def test_verifier_prefers_installed_package(tmp_path: Path) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    original = Path(__file__).resolve().parents[3] / "scripts" / "verify_model_update.py"
    script = scripts / original.name
    shutil.copyfile(original, script)
    adjacent = tmp_path / "alphahebe"
    adjacent.mkdir()
    (adjacent / "__init__.py").write_text("raise AssertionError('source shadowed installation')\n")

    result = subprocess.run(
        [sys.executable, "-I", str(script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "--skip-full-reload" in result.stdout


def _save_checkpoint(path: Path, tensors: dict) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    path.mkdir()
    safetensors.save_file(tensors, path / "model.safetensors")


def test_streaming_comparison_records_real_tensor_change(tmp_path, verifier) -> None:
    torch = pytest.importorskip("torch")
    baseline, candidate = tmp_path / "baseline", tmp_path / "candidate"
    _save_checkpoint(
        baseline,
        {
            "model.embed_tokens.weight": torch.zeros((2, 3)),
            "model.norm.weight": torch.ones(3),
        },
    )
    _save_checkpoint(
        candidate,
        {
            "model.embed_tokens.weight": torch.zeros((2, 3)),
            "model.norm.weight": torch.tensor([1.0, 1.5, 1.0]),
        },
    )
    result = verifier["compare_checkpoints"](baseline, candidate)
    assert result["tensor_count"] == 2
    assert result["changed_tensor_count"] == 1
    assert result["max_abs_difference"] == pytest.approx(0.5)
    assert result["adapter_residue_absent"] is True


def test_streaming_comparison_rejects_unchanged_and_adapter_residue(tmp_path, verifier) -> None:
    torch = pytest.importorskip("torch")
    baseline, same, adapter = tmp_path / "baseline", tmp_path / "same", tmp_path / "adapter"
    tensors = {"model.norm.weight": torch.ones(3)}
    _save_checkpoint(baseline, tensors)
    _save_checkpoint(same, tensors)
    _save_checkpoint(adapter, {"base_model.model.lora_A.weight": torch.ones(3)})
    with pytest.raises(ValueError, match="no numerical tensor changes"):
        verifier["compare_checkpoints"](baseline, same)
    with pytest.raises(ValueError, match="adapter residue"):
        verifier["compare_checkpoints"](baseline, adapter)


def test_rejected_gate_selects_exported_candidate(tmp_path, verifier) -> None:
    run = tmp_path / "run"
    selected, candidate = run / "exported-model", run / "exported-candidate"
    selected.mkdir(parents=True)
    candidate.mkdir()
    (run / "summary.json").write_text(
        json.dumps(
            {
                "algorithm": "sft",
                "decision": {"outcome": "retained"},
                "artifacts": {
                    "exported_model": str(selected),
                    "exported_candidate": str(candidate),
                },
            }
        )
    )
    _, key, path = verifier["select_candidate"](run)
    assert key == "exported_candidate"
    assert path == candidate.resolve()

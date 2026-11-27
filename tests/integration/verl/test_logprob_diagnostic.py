"""Numerical evidence must distinguish logprob gates from probability ratios."""

import importlib.util
import json
import math
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[3] / "examples/model_opt_methods/diagnostics/diagnose_logprob.py"
_SPEC = importlib.util.spec_from_file_location("logprob_diagnostic", _SCRIPT)
diagnostic = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(diagnostic)


def test_logprob_gate_is_not_the_ratio_band():
    reference = [-2.0] * 4
    observed = [-1.94, -2.1, -1.7, -2.4]
    result = diagnostic.comparison(reference, observed)
    assert result["count_abs_over_0.05"] == 4
    assert result["count_ratio_outside_0.8_1.2"] == 2
    assert result["ratio_min"] == pytest.approx(math.exp(-0.4))
    assert result["ratio_max"] == pytest.approx(math.exp(0.3))
    assert result["signed_observed_minus_reference"] == pytest.approx([0.06, -0.1, 0.3, -0.4])


@pytest.mark.parametrize("observed", [[], [-1.0, -2.0], [float("nan")], [0.1], [True]])
def test_invalid_or_misaligned_probabilities_are_rejected(observed):
    with pytest.raises(ValueError):
        diagnostic.comparison([-1.0], observed)


@pytest.mark.parametrize("ids", [[], [-1], [True], [2.0]])
def test_invalid_raw_tokens_are_rejected(tmp_path, ids):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{"name": "bad", "prompt_ids": ids}]}))
    with pytest.raises(ValueError):
        diagnostic.read_cases(path)


def test_duplicate_case_names_are_rejected(tmp_path):
    path = tmp_path / "cases.json"
    case = {"name": "same", "prompt_ids": [1, 2], "response_ids": [3]}
    path.write_text(json.dumps({"cases": [case, case]}))
    with pytest.raises(ValueError, match="Duplicate"):
        diagnostic.read_cases(path)


def test_unrepresentable_ratio_is_rejected_instead_of_writing_infinite_json():
    with pytest.raises(ValueError, match="finite ratio"):
        diagnostic.comparison([-1000.0], [-0.1])


def test_explicit_null_response_is_not_an_uncaptured_case(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [{"name": "x", "prompt_ids": [1], "response_ids": None}]}))
    with pytest.raises(ValueError, match="response_ids"):
        diagnostic.read_cases(path)


def test_replay_rejects_foreign_checkpoint_before_loading_model(tmp_path):
    from examples.model_opt_methods.diagnostics._logprob_trace import replay_hf_routes

    (tmp_path / "identity.json").write_text(json.dumps({"tokens_sha256": "foreign"}))
    with pytest.raises(ValueError, match="different token sequence or checkpoint"):
        replay_hf_routes(None, tmp_path, {"tokens_sha256": "expected"})


def test_masked_tokens_cannot_silently_enter_the_unpadded_comparison(tmp_path):
    case = {"name": "masked", "prompt_ids": [1], "response_ids": [2, 3], "response_mask": [1, 0]}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [case]}))
    with pytest.raises(ValueError, match="all-one response mask"):
        diagnostic.read_cases(path)


def test_layer_comparison_rejects_different_tokens_before_reading_arrays(tmp_path):
    pytest.importorskip("numpy")
    from examples.model_opt_methods.diagnostics.analyze_logprob_trace import analyze

    for name in ("reference", "observed"):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "identity.json").write_text(json.dumps({"tokens_sha256": name}))
    with pytest.raises(ValueError, match="identical tokens and checkpoint"):
        analyze(tmp_path / "reference", tmp_path / "observed")


@pytest.mark.parametrize("positions", [[0, 0], [0, 2], [1, 2]])
def test_replay_rejects_duplicate_padded_or_missing_positions(tmp_path, positions):
    np = pytest.importorskip("numpy")
    from examples.model_opt_methods.diagnostics._logprob_trace import read_layer

    np.savez(
        tmp_path / "layer-00-call-0000.npz",
        positions=positions,
        hidden=np.zeros((2, 2048)),
        router_logits=np.zeros((2, 256)),
        expert_ids=np.tile(np.arange(8), (2, 1)),
        expert_weights=np.ones((2, 8)) / 8,
    )
    with pytest.raises(ValueError, match="each unpadded token position"):
        read_layer(tmp_path, 0)

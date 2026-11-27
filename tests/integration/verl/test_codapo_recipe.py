"""The documented CoDaPO recipe binds the canonical model training request."""

import json
from pathlib import Path

import pytest

from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest
from examples.model_opt_methods.run_codapo import load_recipe

RECIPE = Path(__file__).resolve().parents[3] / "tests" / "profiles" / "codapo.example.json"


def test_recipe_binds_checkpoint_and_step_budget(tmp_path):
    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"fixture"}')
    (model / "model.safetensors").write_bytes(b"fixture weights")
    (model / "tokenizer.json").write_text("{}")
    (model / "tokenizer_config.json").write_text('{"chat_template":"{{ messages }}"}')
    recipe = json.loads(RECIPE.read_text())
    recipe["checkpoint_path"] = str(model)
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    loaded, request = load_recipe(recipe_path)
    assert loaded == recipe
    EvaluationEnvelope(**loaded["training_envelope"])
    assert request.algorithm == "codapo" and request.total_steps == 2
    assert request.codapo.repeat_count == 2
    assert request.sampling.policy == request.checkpoint.policy
    assert ModelTrainingRequest.from_dict(request.to_dict()) == request
    recipe["training"]["total_steps"] = 3
    recipe_path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="complete pairs"):
        load_recipe(recipe_path)

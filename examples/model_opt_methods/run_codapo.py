"""Run a caller-configured CoDaPO training recipe in the verified CUDA environment."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.bindings.huggingface import capture_checkpoint
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest


def load_recipe(path):
    recipe = json.loads(path.read_text())
    required = {
        "checkpoint_path",
        "trainer_python",
        "gpu",
        "job_timeout_seconds",
        "training_envelope",
        "training",
    }
    if set(recipe) - {"harness"} != required:
        raise ValueError(
            "CoDaPO recipe requires explicit model, trainer, GPU, timeout and training"
        )
    training = recipe["training"]
    if training.get("algorithm") != "codapo":
        raise ValueError("recipe training.algorithm must be codapo")
    checkpoint = capture_checkpoint(recipe["checkpoint_path"])
    request = ModelTrainingRequest.from_dict(
        {
            **training,
            "checkpoint": asdict(checkpoint),
            "sampling": {**training["sampling"], "policy": asdict(checkpoint.policy)},
        }
    )
    return recipe, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    recipe, request = load_recipe(args.recipe)
    backend = VerlTrainingBackend(
        recipe["trainer_python"],
        args.output,
        EvaluationEnvelope(**recipe["training_envelope"]),
        gpu=recipe["gpu"],
        harness=ModelHarnessConfig(**recipe["harness"]) if recipe.get("harness") else None,
        timeout_seconds=recipe["job_timeout_seconds"],
    )
    result = backend.train(request, job_id="codapo")
    print(result.receipt_path)


if __name__ == "__main__":
    main()

"""Launch an explicit RewardFlow or OPD recipe through the owned verl job backend."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.backends.verl.runtime.jobs import VerlTrainingBackend
from alphahebe.integrations.diana.models.config import ModelHarnessConfig
from alphahebe.integrations.diana.runtime.execution import EvaluationEnvelope
from alphahebe.optimization.lifecycle.contracts.training import ModelTrainingRequest


def load_recipe(filename):
    recipe = json.loads(filename.read_text())
    if set(recipe) - {"backend", "training_envelope", "request", "harness"}:
        raise ValueError("unknown on-policy recipe fields")
    value = dict(recipe["request"])
    if value["algorithm"] not in {"rewardflow", "opd"}:
        raise ValueError("this example requires a RewardFlow or OPD recipe")
    checkpoint = ModelCheckpoint.from_dict(json.loads(Path(value["checkpoint"]).read_text()))
    value["checkpoint"] = asdict(checkpoint)
    value["sampling"] = {**value["sampling"], "policy": asdict(checkpoint.policy)}
    if value.get("opd") is not None:
        settings = dict(value["opd"])
        settings["teacher"] = json.loads(Path(settings["teacher"]).read_text())
        value["opd"] = settings
    return recipe, ModelTrainingRequest.from_dict(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--compose-only", action="store_true")
    args = parser.parse_args()
    recipe, request = load_recipe(args.recipe)
    harness = recipe.get("harness")
    backend = VerlTrainingBackend(
        training_envelope=EvaluationEnvelope(**recipe["training_envelope"]),
        harness=ModelHarnessConfig(**harness) if harness is not None else None,
        **recipe["backend"],
    )
    backend.validate_request(request)
    if args.compose_only:
        print(
            json.dumps({"request_digest": request.digest, "request": request.to_dict()}, indent=2)
        )
        return
    result = backend.train(request, job_id=args.job_id)
    print(result.receipt_path)


if __name__ == "__main__":
    main()

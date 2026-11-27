"""Compose explicit checkpoint recipes with trusted trainer and evaluator bindings.

This adapter imports no training provider. The controller keeps sampling, search
and protected promotion separate, and never automatically resumes paid jobs.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.optimization.lifecycle.contracts.sampling import SamplingPlan
from alphahebe.optimization.lifecycle.contracts.training import (
    ModelSearchBudget,
    ModelTrainingRequest,
)
from alphahebe.optimization.lifecycle.model import ModelOptimizationController
from alphahebe.optimization.lifecycle.selection.scoring import ScoringConfig
from alphahebe.optimization.methods.model.codapo import CoDaPOConfig
from alphahebe.optimization.methods.model.opd.config import OPDConfig
from alphahebe.optimization.methods.model.rewardflow.config import RewardFlowConfig
from alphahebe.optimization.methods.model.sft.selection import SFTSelection
from alphahebe.runs import RunRepository
from alphahebe.workflows.fixed.task import (
    ModelTask,
    call_factory,
    check_target_identity,
    factory_identity,
    require_keys,
)


def _checkpoint(descriptor):
    if "manifest" in descriptor:
        checkpoint = ModelCheckpoint.from_dict(
            json.loads(Path(descriptor["manifest"]).read_text(encoding="utf-8"))
        )
        checkpoint.resolve_directory()
        return checkpoint
    return ModelCheckpoint.capture(
        descriptor["directory"],
        format=descriptor["format"],
        tokenizer_files=tuple(descriptor["tokenizer_files"]),
        template_files=tuple(descriptor["template_files"]),
    )


def _recipes(spec, checkpoint, *, seed):
    if isinstance(spec, list):
        named = {}
        for record in spec:
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise ValueError("Recipe lists require mappings with explicit id")
            name = record["id"]
            if name in named:
                raise ValueError(f"Duplicate model recipe id: {name}")
            named[name] = {key: value for key, value in record.items() if key != "id"}
        spec = named
    if not isinstance(spec, dict) or not spec:
        raise ValueError("Model candidates require nonempty named recipes")
    result = {}
    allowed = {field.name for field in fields(ModelTrainingRequest)} - {"checkpoint"}
    sampling_fields = {field.name for field in fields(SamplingPlan)} - {"policy"}
    selection_fields = {field.name for field in fields(SFTSelection)}
    for name, record in spec.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(record, dict):
            raise ValueError("Model recipes need nonempty names and mappings")
        require_keys(record, allowed, f"recipe {name}")
        value = dict(record)
        sampling = value.get("sampling")
        if not isinstance(sampling, dict):
            raise ValueError(f"Recipe {name} requires explicit sampling")
        require_keys(sampling, sampling_fields, f"recipe {name} sampling")
        sampling = {"seed": seed, **sampling}
        value["sampling"] = SamplingPlan(policy=checkpoint.policy, **sampling)
        selection = value.get("data_selection")
        if selection is not None:
            if not isinstance(selection, dict):
                raise ValueError(f"Recipe {name} data_selection must be a mapping")
            require_keys(selection, selection_fields, f"recipe {name} data_selection")
            value["data_selection"] = SFTSelection(**selection)
        if value.get("rewardflow") is not None:
            value["rewardflow"] = RewardFlowConfig(**value["rewardflow"])
        if value.get("opd") is not None:
            opd = dict(value["opd"])
            opd["teacher"] = _checkpoint(opd["teacher"])
            value["opd"] = OPDConfig(**opd)
        if value.get("codapo") is not None:
            if not isinstance(value["codapo"], dict):
                raise ValueError(f"Recipe {name} codapo must be a mapping")
            require_keys(
                value["codapo"],
                {field.name for field in fields(CoDaPOConfig)},
                f"recipe {name} codapo",
            )
            value["codapo"] = CoDaPOConfig(**value["codapo"])
        result[name] = ModelTrainingRequest(checkpoint=checkpoint, **value)
    return result


def _identity(owner, label):
    identity = getattr(owner, "public_identity", None)
    if not isinstance(identity, Mapping) or not identity:
        raise ValueError(f"{label} requires an explicit public_identity")
    return json.loads(json.dumps(dict(identity), allow_nan=False))


def validate_model_config(config):
    if config.candidate["kind"] != "model" or config.search["kind"] != "model":
        raise ValueError("Model composition requires the model candidate space and search method")
    if config.run["resume"]:
        raise ValueError("Model pipeline automatic resume is unsupported; inspect retained history")
    if config.acceptance["promotion"] != "independent":
        raise ValueError("Model search requires independent protected promotion")
    if config.search["scoring"] != json.loads(json.dumps(asdict(ScoringConfig()))):
        raise ValueError("Model search does not yet support workflow composite scoring")
    if config.search["batches"] != {
        "reflection_size": 1,
        "extra_size": 0,
        "module_selector": "round_robin",
        "use_merge": False,
    }:
        raise ValueError("Model sampling is declared per recipe; workflow batches are unsupported")
    if config.search["revision"]["strategy"] != "repair-until-pass":
        raise ValueError("Model search supports conditional repair-until-pass revisions only")
    if config.search["session_retry_limit"] or config.search["controller_session_rollover"]:
        raise ValueError("Model optimizer session retry/rollover is unsupported")


def create_model_task(config, context):
    """Bind verified weights and complete model recipes before any training."""
    validate_model_config(config)
    task_options = config.task["options"]
    candidate_options = config.candidate["options"]
    execution_options = config.execution["options"]
    acceptance_options = config.acceptance["options"]
    require_keys(task_options, {"feedback", "feedback_identity"}, "model task")
    require_keys(candidate_options, {"recipes", "max_training_steps"}, "model candidate")
    require_keys(
        execution_options, {"trainer", "search_collector", "model_identity"}, "model execution"
    )
    require_keys(acceptance_options, {"promotion"}, "model acceptance")
    if not {"trainer", "search_collector"} <= set(execution_options):
        raise ValueError("Model execution requires trainer and search_collector factories")
    if "promotion" not in acceptance_options:
        raise ValueError("Independent model promotion requires a protected collector factory")
    if not {"recipes", "max_training_steps"} <= set(candidate_options):
        raise ValueError("Model candidate requires recipes and max_training_steps")
    checkpoint = _checkpoint(config.models["initial_checkpoint"])
    recipes = _recipes(candidate_options["recipes"], checkpoint, seed=config.run["seed"])
    budget = ModelSearchBudget(
        max_training_jobs=config.search["iterations"],
        max_training_steps=candidate_options["max_training_steps"],
        max_evaluations=config.search["max_trials"],
    )
    for name, request in recipes.items():
        if request.total_steps > budget.max_training_steps:
            raise ValueError(f"Recipe {name} exceeds the entire model training step budget")
    repository = context.get("repository")
    if repository is None:
        repository = RunRepository(Path(context["output"]) / "repository")
    if not isinstance(repository, RunRepository):
        raise TypeError("Model factory context repository must be a RunRepository")
    context = {
        **context,
        "base_dir": config.base_dir,
        "config": config,
        "resume": False,
        "checkpoint": checkpoint,
        "model": config.models.get("target"),
        "models": config.models,
        "target_model": config.models.get("target"),
        "repository": repository,
    }
    specs = {
        "trainer": execution_options["trainer"],
        "search_collector": execution_options["search_collector"],
        "promotion": acceptance_options["promotion"],
    }
    bindings = {
        name: factory_identity(spec, base_dir=config.base_dir) for name, spec in specs.items()
    }
    trainer = call_factory(specs["trainer"], context)
    search = call_factory(specs["search_collector"], context)
    promotion = call_factory(specs["promotion"], context)
    owners = {"trainer": trainer, "search": search, "promotion": promotion}
    identities = {name: _identity(owner, name) for name, owner in owners.items()}
    if not callable(getattr(trainer, "train", None)) or any(
        not callable(getattr(owner, "collect", None)) for owner in (search, promotion)
    ):
        raise TypeError("Model bindings must provide train and collect implementations")
    model_identity_spec = execution_options.get("model_identity")
    if model_identity_spec is None:
        effective_model = getattr(search, "model_identity", None)
    else:
        bindings["model_identity"] = factory_identity(model_identity_spec, base_dir=config.base_dir)
        effective_model = call_factory(model_identity_spec, {**context, **owners})
    check_target_identity(config.models.get("target"), effective_model)
    feedback_spec = task_options.get("feedback")
    if feedback_spec is None:
        feedback = getattr(search, "feedback", None)
    else:
        bindings["feedback"] = factory_identity(feedback_spec, base_dir=config.base_dir)
        feedback = call_factory(feedback_spec, {**context, **owners})
    feedback_identity = task_options.get("feedback_identity")
    if not callable(feedback) or not isinstance(feedback_identity, dict) or not feedback_identity:
        raise ValueError("Model search feedback requires a callable and explicit feedback_identity")
    return ModelTask(
        controller=ModelOptimizationController(repository, trainer, promotion),
        checkpoint=checkpoint,
        recipes=recipes,
        search=search,
        feedback=feedback,
        feedback_identity=feedback_identity,
        budget=budget,
        identity={
            "adapter": "alphahebe.model-task.v1",
            "bindings": bindings,
            "runtimes": identities,
            "target_model": effective_model,
            "checkpoint": asdict(checkpoint),
        },
    )

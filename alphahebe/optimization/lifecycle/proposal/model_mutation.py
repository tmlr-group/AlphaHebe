"""Parameterize caller-bound recipes and dispatch through the training controller."""

from __future__ import annotations

import copy
from dataclasses import replace

from alphahebe.artifacts.model import ModelCheckpoint


class ModelMutation:
    """Training effects remain with ModelOptimizationController, never the agent."""

    def __init__(self, controller, run_id, trainer_binding):
        self.controller = controller
        self.run_id = run_id
        self.trainer_binding = trainer_binding

    def prepare_request(self, template, checkpoint, candidate_id):
        return replace(
            template,
            checkpoint=checkpoint,
            sampling=replace(
                template.sampling,
                policy=checkpoint.policy,
                round_id=f"{template.sampling.round_id}:{candidate_id}",
            ),
        )

    def train(self, request, parent_version, candidate_id, *, diagnosis, recipe_id, repair_attempt):
        return self.controller._train_candidate(
            self.run_id,
            request,
            parent_version,
            key=f"model-search:{candidate_id}",
            trainer_binding=self.trainer_binding,
            diagnostics={
                "diagnosis": copy.deepcopy(diagnosis),
                "recipe_id": recipe_id,
                "repair_attempt": repair_attempt,
            },
        )

    def load_checkpoint(self, version):
        return ModelCheckpoint.from_payload(
            self.controller.repository.load_payload(version.version_id)
        )

    def verify_fixed_policy(self, trained, parent):
        if (
            trained.format != parent.format
            or trained.policy.tokenizer_digest != parent.policy.tokenizer_digest
            or trained.policy.chat_template_digest != parent.policy.chat_template_digest
        ):
            raise ValueError("Model training changed the fixed format/tokenizer/template")

"""Optimizer-agent tools for diagnosed SFT/GRPO checkpoint candidates.

ModelSearch owns budgets, evidence and acceptance; this adapter grants the same
bounded tools to Pi or another session without importing a training provider.
"""

from __future__ import annotations

import copy
from dataclasses import asdict

from alphahebe.optimization.lifecycle.contracts.session import OptimizerSessionResult, OptimizerTool
from alphahebe.optimization.skills import load_skill

_TEXT = {"type": "string", "minLength": 1}


def _object(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


class AgentModelOptimizer:
    """Choose among complete caller-authorized recipes; never grant launch settings."""

    def __init__(self, *, session, objective, max_tool_calls=128, run_identity=None):
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be nonempty")
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        from alphahebe._internal.json_file import digest

        if run_identity is not None and not isinstance(run_identity, dict):
            raise TypeError("run_identity must be a mapping")
        digest(run_identity)
        self.run_identity = copy.deepcopy(run_identity)
        self.session, self.objective, self.max_calls = session, objective, max_tool_calls
        self.skills = (load_skill("model-training"), load_skill("diagnose"))

    @property
    def identity(self):
        from alphahebe._internal.json_file import digest

        return {
            "schema": "alphahebe.agent-model-optimizer.v1",
            **({"run_identity_digest": digest(self.run_identity)} if self.run_identity else {}),
            "session": copy.deepcopy(dict(self.session.identity)),
            "objective": self.objective,
            "max_tool_calls": self.max_calls,
            "skills": [{"name": skill.name, "sha256": skill.sha256} for skill in self.skills],
        }

    def optimize(self, state):
        binding = self.identity
        definitions = (
            ("read_state", "Read model candidates, authorized recipes and remaining budgets.", {}),
            (
                "read_evidence",
                "Read authorized search observations, including unmet repairs.",
                {"candidate_id": _TEXT},
            ),
            (
                "evaluate_candidate",
                "Measure this checkpoint once on fixed training search tasks.",
                {"candidate_id": _TEXT},
            ),
            (
                "record_diagnosis",
                "Bind a falsifiable diagnosis to an accepted parent's evidence.",
                {
                    "candidate_id": _TEXT,
                    "evidence_ids": {"type": "array", "items": _TEXT, "minItems": 1},
                    **{
                        key: _TEXT
                        for key in ("finding", "hypothesis", "proposed_change", "validation_plan")
                    },
                },
            ),
            (
                "record_repair_checks",
                "Freeze repair/preservation output checks before training.",
                {
                    "diagnosis_id": _TEXT,
                    "checks": {
                        "type": "array",
                        "minItems": 1,
                        "items": _object(
                            {
                                "evidence_id": _TEXT,
                                "kind": {"type": "string", "enum": ["repair", "preserve"]},
                                "path": {"type": "array", "items": _TEXT, "minItems": 1},
                                "expected": {},
                            }
                        ),
                    },
                },
            ),
            (
                "train_model",
                "Run one bounded SFT/GRPO recipe against the measured parent.",
                {"parent_id": _TEXT, "diagnosis_id": _TEXT, "recipe_id": _TEXT},
            ),
            (
                "revise_model",
                "Train from the pending repair checkpoint; keep its original checks.",
                {"candidate_id": _TEXT, "recipe_id": _TEXT},
            ),
            (
                "finish",
                "Select an accepted checkpoint or baseline; independent promotion follows.",
                {"candidate_id": _TEXT, "reason": _TEXT},
            ),
        )
        calls = 0

        def handler(name, properties):
            def call(arguments):
                nonlocal calls
                try:
                    if state.fatal is not None or state.selected is not None:
                        raise RuntimeError("Model search is already stopped")
                    if calls >= self.max_calls:
                        raise RuntimeError("Model optimizer tool budget exhausted")
                    calls += 1
                    if not isinstance(arguments, dict) or set(arguments) != set(properties):
                        raise ValueError("Tool arguments must match the declared schema")
                    state._bindings()
                    state._audit(
                        "model-tool-intent",
                        diagnostics={
                            "name": name,
                            "arguments": copy.deepcopy(arguments),
                            "call": calls,
                        },
                    )
                    result = getattr(state, name)(**copy.deepcopy(arguments))
                    state._audit(
                        "model-tool-receipt",
                        diagnostics={
                            "name": name,
                            "result": copy.deepcopy(result),
                            "call": calls,
                        },
                    )
                    return result
                except BaseException as error:
                    state.fatal = error
                    raise

            return call

        tools = tuple(
            OptimizerTool(name, description, _object(properties), handler(name, properties))
            for name, description, properties in definitions
        )
        result = self.session.run(
            self.objective,
            system_prompt=(
                "Optimize the bound target model using diagnosed SFT/GRPO training. "
                "Evaluate baseline, read authorized evidence, record diagnosis and output checks, "
                "choose a supplied recipe, train and evaluate. Revise unmet repairs within the "
                "controller allowance or retain baseline. Never request paths, devices, "
                "credentials "
                "or held-out data. The controller owns budgets and independent promotion. "
                "Tool errors stop this run; no external dispatch is automatically retried."
            ),
            skills=self.skills,
            tools=tools,
            on_event=lambda event: None,
        )
        if not isinstance(result, OptimizerSessionResult) or self.identity != binding:
            state.fatal = RuntimeError("Model optimizer session identity/result changed")
            raise state.fatal
        state._audit("model-optimizer-session", diagnostics=asdict(result))

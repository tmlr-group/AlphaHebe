"""Compile a bounded, optimizer-editable Pi workflow into a native extension."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from alphahebe._internal.deadline import Deadline
from alphahebe.artifacts import ArtifactPayload
from alphahebe.artifacts.configuration import validate_configuration_candidate
from alphahebe.artifacts.structured import ConfigSelector
from alphahebe.integrations.diana.runtime.artifacts import (
    ConfigurationArtifactAdapter,
    DianaAgentConfigCodec,
    canonical_bytes,
)
from alphahebe.integrations.diana.runtime.execution import DianaExecutor, EvaluationEnvelope
from alphahebe.integrations.diana.runtime.native import native_harness
from alphahebe.optimization.evidence import ExecutionEvidence

PI_WORKFLOW_KEY = "pi_workflow"
INITIAL_PI_WORKFLOW = {"draft_guidance": "", "steps": []}

_SELECTOR = ConfigSelector(("config", PI_WORKFLOW_KEY))
_MAX_STEPS = 2
_MAX_GUIDANCE = 4096
_CONDITIONS = ("always", "code_present", "code_missing")
_OPERATOR_GUIDANCE = {
    "review": (
        "Review the latest proposed program against the task. Correct any problems you find."
    ),
    "revise": "Produce an improved program using the task, latest attempt and available evidence.",
}
_PRIVATE_BINDINGS = {"candidate_root", "candidate_entry", "candidate_digest", "_execution_id"}
_ENTRYPOINT = "workflow.mjs"

_EXTENSION = r"""
export default function registerWorkflow(pi) {
  if (workflow.draft_guidance) {
    pi.on("before_agent_start", (event) => ({
      systemPrompt: event.systemPrompt + "\n\nDraft guidance: " + workflow.draft_guidance,
    }));
  }

  if (!workflow.steps.length) return;
  let turns = 0;
  let nextStep = 0;
  pi.on("turn_end", ({ message }) => {
    // Both the native budget and the workflow count the entire Pi session.
    turns += 1;
    if (turns >= maxTurns || message?.role !== "assistant" || message.stopReason !== "stop") return;
    const content = message.content ?? [];
    if (content.some((block) => block.type === "toolCall")) return;
    const text = content.filter((block) => block.type === "text")
      .map((block) => block.text).join("\n");
    // Diana owns retrying reasoning-only turns. A workflow must not queue a
    // second request on the same turn when that retry may already be scheduled.
    if (!text.trim()) return;
    const codeFence = /\x60{3}(?:python|py)?[ \t]*\r?\n[\s\S]+?\n[ \t]*\x60{3}/i;
    const hasCode = codeFence.test(text);
    while (nextStep < workflow.steps.length) {
      const step = workflow.steps[nextStep++];
      if ((step.when === "code_present" && !hasCode) ||
          (step.when === "code_missing" && hasCode)) {
        continue;
      }
      const instructions = [
        operators[step.operator],
        step.guidance,
        "Return the complete final Python program in a single fenced code block.",
      ].filter(Boolean).join("\n");
      pi.sendUserMessage(instructions, { deliverAs: "followUp" });
      return;
    }
  });
}
"""


def _validate_guidance(value: object) -> None:
    if not isinstance(value, str) or len(value) > _MAX_GUIDANCE or "\0" in value:
        raise ValueError(f"Pi workflow guidance must be text of at most {_MAX_GUIDANCE} characters")


def validate_pi_workflow(workflow: object) -> None:
    if not isinstance(workflow, dict) or set(workflow) != {"draft_guidance", "steps"}:
        raise ValueError("Pi workflow requires draft_guidance and steps")
    _validate_guidance(workflow["draft_guidance"])
    steps = workflow["steps"]
    if not isinstance(steps, list) or len(steps) > _MAX_STEPS:
        raise ValueError(f"Pi workflow supports at most {_MAX_STEPS} follow-up steps")
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"operator", "when", "guidance"}:
            raise ValueError("Pi workflow steps require an operator, condition and guidance")
        if step["operator"] not in tuple(_OPERATOR_GUIDANCE) or step["when"] not in _CONDITIONS:
            raise ValueError("Pi workflow step has an unsupported operator or condition")
        _validate_guidance(step["guidance"])


class PiWorkflowCodec(DianaAgentConfigCodec):
    def validate(self, config: dict) -> None:
        super().validate(config)
        if config["name"] != "pi":
            raise ValueError("Pi workflow requires the Pi native harness")
        validate_pi_workflow(config["config"].get(PI_WORKFLOW_KEY))


class PiWorkflowArtifactAdapter(ConfigurationArtifactAdapter):
    """Expose the Pi workflow graph as the sole mutable AFlow artifact field."""

    codec_type = PiWorkflowCodec

    def __init__(self, repository, run_id, *, policy, method_id="aflow"):
        if policy.allowed_selectors != {_SELECTOR}:
            raise ValueError("Only the Pi workflow graph may change in this route")
        super().__init__(repository, run_id, policy=policy, method_id=method_id)

    def operator_description(self) -> str:
        return (
            "The draft stage uses the original solver and optional draft_guidance. "
            "Add, remove or reorder up to two follow-up steps to change execution flow. "
            'A step example is {"operator":"review","when":"code_present","guidance":""}. '
            "Use operator review or revise. Set when to always, code_present or code_missing "
            "to branch on the preceding completed response in this Pi session. "
            "Use the existing task, tools and model, and keep all code and task answers "
            "out of guidance. Put the workflow in config.pi_workflow."
        )

    def validate_candidate(self, incumbent: dict, candidate: dict, mutation_policy: object) -> None:
        if mutation_policy != self.policy:
            raise ValueError("Mutation policy does not match the bound adapter")
        self.codec.validate(candidate)
        validate_configuration_candidate(incumbent, candidate, self.policy)


def _extension_source(workflow: dict, max_turns: int) -> str:
    validate_pi_workflow(workflow)
    if type(max_turns) is not int or max_turns < 1:
        raise ValueError("Pi workflow requires a positive inherited max_turns")
    return (
        f"const workflow = {json.dumps(workflow, sort_keys=True)};\n"
        f"const operators = {json.dumps(_OPERATOR_GUIDANCE, sort_keys=True)};\n"
        f"const maxTurns = {max_turns};\n" + _EXTENSION
    )


def split_pi_workflow_agent(agent: dict) -> tuple[dict, dict]:
    """Extract the validated workflow and the fixed Diana solver material."""
    material = PiWorkflowCodec().load(agent)
    config = material["config"]
    if _PRIVATE_BINDINGS.intersection(config):
        raise ValueError("Pi workflow runtime owns candidate paths and execution identifiers")
    workflow = config.pop(PI_WORKFLOW_KEY)
    if type(config.get("max_turns")) is not int or config["max_turns"] < 1:
        raise ValueError("Pi workflow requires a positive inherited max_turns")
    return material, workflow


class PiWorkflowDianaExecutor(DianaExecutor):
    """Mount only the trusted extension generated from a checked workflow."""

    def __init__(self, output_root: str | Path, envelope: EvaluationEnvelope, *, agent: dict):
        fixed, _ = split_pi_workflow_agent(agent)
        native_harness().validate_config(fixed["config"], harness="pi")
        self._fixed_material = canonical_bytes(fixed)
        super().__init__(output_root, envelope)
        self.identity.update(
            source_executor="pi_workflow",
            pi_workflow_compiler=hashlib.sha256(
                _extension_source(INITIAL_PI_WORKFLOW, fixed["config"]["max_turns"]).encode()
            ).hexdigest(),
            pi_workflow_agent=hashlib.sha256(self._fixed_material).hexdigest(),
        )
        self.evaluator_digest = hashlib.sha256(canonical_bytes(self.identity)).hexdigest()

    def execute(
        self, payload: ArtifactPayload, *, candidate_id: str, timeout_s: float | None = None
    ) -> ExecutionEvidence:
        deadline = Deadline(timeout_s)
        material, workflow = split_pi_workflow_agent(DianaAgentConfigCodec().load(payload))
        if canonical_bytes(material) != self._fixed_material:
            raise PermissionError("Pi workflow candidate changed its immutable solver binding")
        with tempfile.TemporaryDirectory(prefix="alphahebe-pi-workflow-") as directory:
            workspace = Path(directory)
            workspace.chmod(0o755)
            path = workspace / _ENTRYPOINT
            path.write_text(
                _extension_source(workflow, material["config"]["max_turns"]), encoding="utf-8"
            )
            path.chmod(0o644)
            material["config"].update(
                candidate_root=str(workspace),
                candidate_entry=_ENTRYPOINT,
                candidate_digest=native_harness().tree_digest(workspace),
            )
            return self._execute_material(
                payload, material, candidate_id=candidate_id, **deadline.kwargs()
            )

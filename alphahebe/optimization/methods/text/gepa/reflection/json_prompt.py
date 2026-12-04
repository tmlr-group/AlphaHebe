"""Strict JSON prompt updates through GEPA's native reflection strategy seam."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass

from alphahebe.optimization.lifecycle.budget import ComputeMeter
from alphahebe.optimization.lifecycle.contracts.generation import MessageLLMError

JSON_INSTRUCTION = (
    '\n\nOutput format override: return only a JSON object with one key, "prompt". '
    "Its value must be the full replacement instruction, without an outer Markdown fence. "
    "Keep any Markdown that belongs inside the instruction."
)


class JSONPromptReflectionAbort(BaseException):
    """Keep invalid JSON out of GEPA's exception-driven reflection retry path."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def _replacement_prompt(raw):
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (TypeError, ValueError) as exc:
        raise MessageLLMError("GEPA reflection returned invalid JSON") from exc
    if (
        not isinstance(value, dict)
        or set(value) != {"prompt"}
        or not isinstance(value["prompt"], str)
        or not value["prompt"].strip()
    ):
        raise MessageLLMError("GEPA reflection requires one non-empty prompt field")
    return value["prompt"]


@dataclass(frozen=True)
class RecordedPromptProposal:
    parent: str
    replacement: str
    meter: ComputeMeter


class JSONPromptReflectionLM:
    """Reuse native prompt rendering and return no updates only on observed exhaustion."""

    def __init__(self, lm, *, recorded_proposal: RecordedPromptProposal | None = None):
        self.lm = lm
        self._recorded_proposal = recorded_proposal
        self.reflection_prompt_template = None
        self.diagnostics = []
        self.identity = {
            "contract": "unique_nonempty_prompt_json_v1",
            "failure_policy": "invalid_model_output_skips_component_v1",
            "instructions_digest": hashlib.sha256(JSON_INSTRUCTION.encode()).hexdigest(),
        }

    def bind_reflection_prompt_template(self, template):
        # The native launcher binds its objective/background-aware standard template.
        self.reflection_prompt_template = template

    @property
    def has_pending_replay(self) -> bool:
        return self._recorded_proposal is not None

    def reflect(self, candidate, reflective_dataset, components_to_update):
        from gepa.proposer.reflective_mutation.reflection_lm import ReflectionProposal
        from gepa.strategies.instruction_proposal import InstructionProposalSignature

        proposal = ReflectionProposal(new_texts={}, prompts={}, raw_lm_outputs={})
        observations = []
        try:
            if self._recorded_proposal is not None:
                recorded = self._recorded_proposal
                if (
                    list(components_to_update) != ["current_candidate"]
                    or candidate.get("current_candidate") != recorded.parent
                    or not reflective_dataset.get("current_candidate")
                ):
                    raise MessageLLMError("GEPA replay did not reach the recorded parent proposal")
                recorded.meter.charge("reflection")
                recorded.meter.record_completed("reflection")
                self._recorded_proposal = None
                proposal.new_texts["current_candidate"] = recorded.replacement
                # The canonical replacement survived, not the provider's raw response.
                observations.append(
                    {
                        "component": "current_candidate",
                        "source": "recorded_proposal",
                        "outcome": "completed",
                        "physical_attempts": 0,
                    }
                )
                proposal.metadata["json_prompt"] = {"observations": observations}
                self.diagnostics.append({"observations": observations})
                return proposal, self
            for name in components_to_update:
                if not reflective_dataset.get(name):
                    continue
                template = self.reflection_prompt_template
                if isinstance(template, dict):
                    template = template.get(name)
                prompt = InstructionProposalSignature.prompt_renderer(
                    {
                        "current_instruction_doc": candidate[name],
                        "dataset_with_feedback": reflective_dataset[name],
                        "prompt_template": template,
                    }
                )
                if not isinstance(prompt, str):
                    raise MessageLLMError("JSON prompt reflection requires text-only feedback")
                prompt += JSON_INSTRUCTION
                raw = self.lm(prompt)
                observed = self.lm.last_batch_observations()
                if len(observed) != 1 or not isinstance(observed[0], Mapping):
                    raise MessageLLMError("JSON prompt reflection requires one observed outcome")
                observation = dict(observed[0])
                outcome = observation.get("outcome")
                if outcome not in {None, "completed", "no_proposal"}:
                    raise MessageLLMError("JSON prompt reflection returned an unknown outcome")
                if outcome == "no_proposal":
                    if raw != "":
                        raise MessageLLMError("Exhausted reflection cannot contain a prompt")
                else:
                    try:
                        proposal.new_texts[name] = _replacement_prompt(raw)
                    except MessageLLMError as exc:
                        # Invalid model text is a rejected proposal, not a
                        # provider/integrity failure or a valid partial prompt.
                        observation = {
                            **observation,
                            "outcome": "no_proposal",
                            "rejection_reason": str(exc),
                        }
                proposal.prompts[name] = prompt
                proposal.raw_lm_outputs[name] = raw
                observations.append({"component": name, **observation})
        except Exception as exc:
            # GEPA retries ordinary Exceptions while building a proposal. A
            # contract error must instead stop, without additional provider calls.
            raise JSONPromptReflectionAbort(exc) from exc
        proposal.metadata["json_prompt"] = {"observations": observations}
        self.diagnostics.append({"observations": observations})
        return proposal, self

"""Bounded official SkillOpt analyst, merge, rewrite and internal gate steps.

The caller supplies only authorized development observations through the existing
adapter and owns its metered optimizer bridge. No complete trainer is invoked.
A failed external stage poisons this step owner; continuation requires explicit
reconciliation, never an automatic replay of unknown model effects.
"""

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from alphahebe._internal.json_file import digest


@dataclass(frozen=True)
class ContrastAnalysis:
    prompt: str
    evidence_digest: str
    failure: tuple[dict, ...]
    success: tuple[dict, ...]


@dataclass(frozen=True)
class MergedRewrite:
    prompt: str
    evidence_digest: str
    payload: dict


@dataclass(frozen=True)
class SkillCandidate:
    prompt: str
    text: str
    evidence_digest: str


class SkillOptSteps:
    """One evidence-to-candidate transaction; selection remains outside it."""

    def __init__(self, adapter):
        self.adapter = adapter
        self._phase = "ready"
        self._pending = None
        self._pending_digest = None

    def _bind(self, result, phase):
        self._pending, self._phase = result, phase
        self._pending_digest = digest(asdict(result))
        return result

    def _matches(self, result, phase):
        return (
            self._phase == phase
            and result is self._pending
            and digest(asdict(result)) == self._pending_digest
        )

    def analyze(self, results, prompt, directory, *, seed, context=""):
        from skillopt.engine.trainer import _normalise_patches

        if self._phase != "ready":
            raise RuntimeError("SkillOpt analyst requires a fresh step owner")
        root = Path(directory)
        observations = deepcopy(list(results))
        if not observations:
            raise ValueError("SkillOpt requires actual development observations")
        traces = {}
        for row in observations:
            score = row.get("hard")
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("SkillOpt requires measured rewards in [0, 1]")
            id = row.get("id")
            if (
                not isinstance(id, str)
                or not id
                or id in {".", ".."}
                or Path(id).name != id
                or id in traces
            ):
                raise ValueError("SkillOpt evidence IDs must be unique safe path components")
            path = root / "rollout" / "predictions" / id / "conversation.json"
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(root.resolve())
            ):
                raise ValueError("SkillOpt requires readable authorized conversation evidence")
            traces[id] = digest(path.read_text())
        evidence = digest({"observations": observations, "traces": traces, "prompt": prompt})
        self._phase = "failed"
        raw = self.adapter.reflect(
            observations,
            prompt,
            str(root),
            prediction_dir=str(root / "rollout/predictions"),
            patches_dir=str(root / "patches"),
            random_seed=seed,
            step_buffer_context=context,
            meta_skill_context="",
        )
        failure, success = _normalise_patches(raw, update_mode="full_rewrite_minibatch")
        analysis = ContrastAnalysis(prompt, evidence, tuple(failure), tuple(success))
        return self._bind(analysis, "analyzed")

    def merge(self, analysis, *, batch_size):
        from skillopt.gradient.aggregate import merge_patches

        if not self._matches(analysis, "analyzed"):
            raise ValueError("SkillOpt merge requires this step's unconsumed analysis")
        self._phase = "failed"
        payload = (
            merge_patches(
                analysis.prompt,
                deepcopy(list(analysis.failure)),
                deepcopy(list(analysis.success)),
                batch_size=batch_size,
                verbose=False,
                workers=1,
                update_mode="full_rewrite_minibatch",
                meta_skill_context="",
            )
            if analysis.failure or analysis.success
            else {}
        )
        merged = MergedRewrite(analysis.prompt, analysis.evidence_digest, deepcopy(payload))
        return self._bind(merged, "merged")

    def rewrite(self, merged):
        """Materialize the official merged full-rewrite candidate, not an extra LLM call."""
        from skillopt.optimizer.update_modes import get_payload_items

        if not self._matches(merged, "merged"):
            raise ValueError("SkillOpt rewrite requires this step's unconsumed merge")
        self._phase = "failed"
        selected = next(
            (
                item
                for item in get_payload_items(merged.payload, "full_rewrite_minibatch")
                if isinstance(item, dict) and str(item.get("new_skill", "")).strip()
            ),
            None,
        )
        text = str(selected["new_skill"]).rstrip() + "\n" if selected else merged.prompt
        candidate = SkillCandidate(merged.prompt, text, merged.evidence_digest)
        return self._bind(candidate, "rewritten")

    def admit(
        self, candidate, *, candidate_score, current_score, best_text, best_score, best_step, step
    ):
        """Run the upstream strict keep-best gate; this is not outer promotion."""
        from skillopt.evaluation.gate import evaluate_gate

        if not self._matches(candidate, "rewritten"):
            raise ValueError("SkillOpt admission requires this step's measured candidate")
        for score in (candidate_score, current_score, best_score):
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("SkillOpt gate requires finite measured scores in [0, 1]")
        result = evaluate_gate(
            candidate.text,
            candidate_score,
            candidate.prompt,
            current_score,
            best_text,
            best_score,
            best_step,
            step,
            metric="hard",
        )
        self._phase, self._pending = "complete", None
        return result

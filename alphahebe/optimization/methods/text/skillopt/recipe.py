"""Compose actual SkillOpt steps over its existing metered task/model adapters."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from alphahebe._internal.json_file import digest
from alphahebe.optimization.methods.text.skillopt.steps import SkillOptSteps
from alphahebe.optimization.skills import load_skill


def component_identity():
    """Bind step implementation and installed guidance before model/task effects."""
    return {
        "recipe": "skillopt-component-steps-v1",
        "upstream": "e4ea6a6771e797ef820cdd8bfea64c57e0481065",
        "sources": {
            name: digest(Path(__file__).with_name(name).read_text())
            for name in ("steps.py", "recipe.py")
        },
        "skills": {
            name: load_skill(name).sha256
            for name in ("diagnosis/success-failure-contrast", "mutation/full-rewrite")
        },
        "resume_supported": False,
    }


class SkillOptGuidance:
    """Freeze and scope packaged guidance for the actual analyst and merge calls."""

    def __init__(self):
        self.bundles = {
            name: load_skill(name)
            for name in ("diagnosis/success-failure-contrast", "mutation/full-rewrite")
        }
        self.active = None
        self.calls = []

    @contextmanager
    def stage(self, name):
        if self.active is not None or name not in self.bundles:
            raise ValueError("Invalid or nested SkillOpt stage guidance")
        self.active = self.bundles[name]
        try:
            yield
        finally:
            self.active = None

    def instructions(self):
        if self.active is None:
            raise RuntimeError("SkillOpt model dispatch lacks an active phase binding")
        self.calls.append({"id": self.active.name, "sha256": self.active.sha256})
        return self.active.instructions


def run_steps(cfg, adapter, guidance, *, steps):
    """One epoch with upstream planning, contrast, merge, rewrite and strict gate.

    Full-loop trainer remains a separately identified migration reference.
    This mode deliberately does not support automatic interrupted continuation.
    """
    from skillopt.engine.trainer import _extract_failure_patterns, _format_step_buffer
    from skillopt.optimizer.update_modes import get_payload_items, short_item_summary
    from skillopt.utils import compute_score, skill_hash

    root = Path(cfg["out_root"])
    adapter.setup(cfg)
    loader = adapter.get_dataloader()
    loader.setup(cfg)
    initial = Path(cfg["skill_init"]).read_text()
    selection = loader.build_eval_batch(
        env_num=cfg["sel_env_num"], split="valid_seen", seed=cfg["seed"], out_root=str(root)
    )
    selection_env = adapter.build_env_from_batch(selection, out_root=str(root))
    baseline = adapter.rollout(selection_env, initial, str(root / "selection_eval_baseline"))
    baseline_score, _ = compute_score(baseline)
    current = best = initial
    current_score = best_score = baseline_score
    best_step = 0
    cache = {skill_hash(initial): baseline_score}
    history, buffer = [], []
    (root / "best_skill.md").write_text(best)
    plan = (
        loader.plan_train_epoch(
            epoch=1,
            steps_per_epoch=steps,
            accumulation=1,
            batch_size=cfg["batch_size"],
            seed=cfg["seed"],
            out_root=str(root),
        )
        if steps
        else []
    )
    for index, batch in enumerate(plan, 1):
        directory = root / "steps" / f"step_{index:04d}"
        directory.mkdir(parents=True)
        env = adapter.build_env_from_batch(batch, out_root=str(root))
        observations = adapter.rollout(
            env, current, str(directory / "rollout"), use_eval_feedback=True
        )
        transaction = SkillOptSteps(adapter)
        with guidance.stage("diagnosis/success-failure-contrast"):
            analysis = transaction.analyze(
                observations,
                current,
                directory,
                seed=batch.seed,
                context=_format_step_buffer(buffer),
            )
        with guidance.stage("mutation/full-rewrite"):
            merged = transaction.merge(analysis, batch_size=cfg["batch_size"])
        candidate = transaction.rewrite(merged)
        record = {
            "step": index,
            "batch_seed": batch.seed,
            "evidence_digest": candidate.evidence_digest,
            "candidate_hash": skill_hash(candidate.text),
        }
        (directory / "candidate_skill.md").write_text(candidate.text)
        if not analysis.failure and not analysis.success:
            record["action"] = "skip_no_patches"
        elif not any(
            isinstance(item, dict) and str(item.get("new_skill", "")).strip()
            for item in get_payload_items(merged.payload, "full_rewrite_minibatch")
        ):
            record["action"] = "skip_no_rewrite"
        else:
            if record["candidate_hash"] not in cache:
                results = adapter.rollout(
                    selection_env, candidate.text, str(directory / "selection_eval")
                )
                cache[record["candidate_hash"]] = compute_score(results)[0]
            measured = cache[record["candidate_hash"]]
            gate = transaction.admit(
                candidate,
                candidate_score=measured,
                current_score=current_score,
                best_text=best,
                best_score=best_score,
                best_step=best_step,
                step=index,
            )
            current, current_score = gate.current_skill, gate.current_score
            best, best_score, best_step = gate.best_skill, gate.best_score, gate.best_step
            record.update(action=gate.action, selection_hard=measured, gate=asdict(gate))
            entry = {
                "step": index,
                "action": gate.action,
                "n_total": len(observations) or 1,
                "n_fail": sum(
                    not row.get("hard") or float(row.get("hard", 0)) < 1e-9 for row in observations
                ),
                "failure_patterns": _extract_failure_patterns(observations, str(directory)),
            }
            if gate.action == "reject":
                entry.update(
                    score_before=current_score,
                    score_after=measured,
                    rejected_edits=[
                        short_item_summary(item, "full_rewrite_minibatch")
                        for item in get_payload_items(merged.payload, "full_rewrite_minibatch")
                        if isinstance(item, dict)
                    ],
                )
            buffer.append(entry)
        record.update(current_score=current_score, best_score=best_score, best_step=best_step)
        history.append(record)
        (directory / "step_record.json").write_text(json.dumps(record, indent=2) + "\n")
        (root / "best_skill.md").write_text(best)
        (root / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    summary = {
        "component_identity": component_identity(),
        "recipe": "skillopt-component-steps-v1",
        "baseline_selection_hard": baseline_score,
        "best_selection_hard": best_score,
        "best_step": best_step,
        "steps": history,
        "skill_calls": guidance.calls,
        "skill_bindings": {name: bundle.sha256 for name, bundle in guidance.bundles.items()},
        "resume_supported": False,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
